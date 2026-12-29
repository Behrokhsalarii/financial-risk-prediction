"""End-to-end, reproducible run: data -> models -> calibration -> test -> policy -> fairness -> artifacts.

Protocol (enforced by code and tests)
------------------------------------
1. Train (60%): all fitting, binning, WoE, capping, medians, SMOTE.
2. Validation (20%): early stopping, hyper-parameter grid, imbalance-method selection,
   challenger selection, Platt calibration.
3. Test (20%): read exactly once, after every choice above is frozen.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from creditrisk import __version__
from creditrisk import metrics as M
from creditrisk.calibration import Platt
from creditrisk.config import ROOT, load_base
from creditrisk.data import MODEL_FEATURES, PROTECTED, SCORECARD_FEATURES, prepare
from creditrisk.fairness import (
    ECOA_AGE_THRESHOLD,
    age_band_table,
    disparate_impact_ratio,
    matched_risk_gap,
)
from creditrisk.models import (
    build_artifact,
    fit_lgbm,
    fit_xgb,
    make_linear,
    make_preprocessor,
    make_rf,
)
from creditrisk.policy import (
    breakeven_pd,
    evaluate_threshold,
    optimal_threshold,
    policy_config,
    profit_curve,
)
from creditrisk.scorecard import Scorecard, default_scorecard
from creditrisk.stability import psi, psi_label

ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
TARGET = "SeriousDlqin2yrs"


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(verbose: bool = True) -> dict[str, Any]:
    t0 = time.time()
    cfg = load_base()
    seed = cfg["seed"]
    q = cfg["caps"]["quantile"]
    gbm = cfg["gbm"]
    pol = policy_config()
    say = print if verbose else (lambda *a, **k: None)
    ARTIFACTS.mkdir(exist_ok=True)
    (REPORTS / "tables").mkdir(parents=True, exist_ok=True)
    (REPORTS / "figures").mkdir(parents=True, exist_ok=True)

    # ---------- 1. data ----------
    train, val, test, dq_log = prepare()
    dq = dq_log | {
        "default_rate_train": float(train[TARGET].mean()),
        "default_rate_validation": float(val[TARGET].mean()),
        "default_rate_test": float(test[TARGET].mean()),
        "missing_rate_income": float(train["MonthlyIncome"].isna().mean()),
        "missing_rate_dependents": float(train["NumberOfDependents"].isna().mean()),
        "rows_sentinel_96_98": dq_log["rows_with_sentinel_codes"],
    }
    say(f"[data] train={len(train)} val={len(val)} test={len(test)} base_rate={dq['default_rate_train']:.4%}")

    # Shared, fitted-on-train preprocessing (caps + medians)
    prep = make_preprocessor(q).fit(train[MODEL_FEATURES].to_numpy(dtype=float))
    caps = prep.steps[0][1].caps_
    medians = prep.steps[1][1].statistics_
    y_tr = train[TARGET].to_numpy().astype(int)
    y_va = val[TARGET].to_numpy().astype(int)
    y_te = test[TARGET].to_numpy().astype(int)
    X_tr_p = prep.transform(train[MODEL_FEATURES].to_numpy(dtype=float))
    X_va_p = prep.transform(val[MODEL_FEATURES].to_numpy(dtype=float))

    # ---------- 2. champion scorecard (train only) ----------
    champion = default_scorecard(SCORECARD_FEATURES).fit(train, y_tr)
    # Recalibrate on VALIDATION (the train-fitted logit is not calibrated on held-out data).
    raw_val_champ = champion.predict_pd(val[SCORECARD_FEATURES])
    champ_platt = Platt().fit(raw_val_champ, y_va)
    champion.recalibrate(champ_platt.coef, champ_platt.intercept)
    scorecard_age = default_scorecard(SCORECARD_FEATURES + PROTECTED).fit(train, y_tr)  # benchmark only
    age_platt = Platt().fit(scorecard_age.predict_pd(val[SCORECARD_FEATURES + PROTECTED]), y_va)
    scorecard_age.recalibrate(age_platt.coef, age_platt.intercept)

    # ---------- 3. imbalance ablation on VALIDATION (controlled: only the method differs) ----------
    from imblearn.over_sampling import SMOTE

    ablation_depth = gbm["grid"]["xgb_max_depth"][0]
    spw = float((y_tr == 0).sum() / (y_tr == 1).sum())
    arms: dict[str, tuple[np.ndarray, np.ndarray, float]] = {
        "none": (X_tr_p, y_tr, 1.0),
        "class_weight": (X_tr_p, y_tr, spw),
    }
    Xs, ys = SMOTE(random_state=seed, k_neighbors=5).fit_resample(X_tr_p, y_tr)
    arms["smote"] = (Xs, ys, 1.0)
    ablation_rows = []
    for name, (Xa, ya, w) in arms.items():
        m = fit_xgb(
            Xa,
            ya,
            X_va_p,
            y_va,
            ablation_depth,
            seed,
            gbm["max_rounds"],
            gbm["early_stopping_rounds"],
            scale_pos_weight=w,
        )
        p_raw = m.predict_proba(X_va_p)[:, 1]
        pl = Platt().fit(p_raw, y_va)
        p_cal = pl.transform(p_raw)
        s_raw = M.summary(y_va, p_raw)
        s_cal = M.summary(y_va, p_cal)
        ablation_rows.append(
            {
                "method": name,
                "auc": s_raw["auc"],
                "average_precision": s_raw["average_precision"],
                "ks": s_raw["ks"],
                "brier_raw": s_raw["brier"],
                "log_loss_raw": s_raw["log_loss"],
                "mean_pd_raw": s_raw["mean_predicted_pd"],
                "base_rate": s_raw["observed_default_rate"],
                "brier_platt": s_cal["brier"],
                "log_loss_platt": s_cal["log_loss"],
                "ece_platt": s_cal["ece"],
                "best_iteration": int(m.best_iteration),
            }
        )
        say(
            f"[ablation] {name:12s} AUC={s_raw['auc']:.4f} AP={s_raw['average_precision']:.4f} "
            f"meanPD={s_raw['mean_predicted_pd']:.4f} logloss_platt={s_cal['log_loss']:.4f}"
        )
    abl = pd.DataFrame(ablation_rows)
    selected_method = str(abl.sort_values("log_loss_platt").iloc[0]["method"])
    Xsel, ysel, wsel = arms[selected_method]
    say(f"[ablation] selected imbalance method on validation: {selected_method}")

    # ---------- 4. challenger grid on VALIDATION ----------
    candidates: list[dict[str, Any]] = []
    for depth in gbm["grid"]["xgb_max_depth"]:
        m = fit_xgb(
            Xsel,
            ysel,
            X_va_p,
            y_va,
            depth,
            seed,
            gbm["max_rounds"],
            gbm["early_stopping_rounds"],
            scale_pos_weight=wsel,
        )
        p_raw = m.predict_proba(X_va_p)[:, 1]
        pl = Platt().fit(p_raw, y_va)
        ll = M.summary(y_va, pl.transform(p_raw))["log_loss"]
        candidates.append(
            {
                "name": f"xgboost_depth{depth}",
                "kind": "xgboost",
                "model": m,
                "platt": pl,
                "val_log_loss": ll,
                "params": {"max_depth": depth},
            }
        )
        say(f"[grid] xgboost depth={depth} val_logloss_platt={ll:.5f}")
    for leaves in gbm["grid"]["lgbm_num_leaves"]:
        m = fit_lgbm(Xsel, ysel, X_va_p, y_va, leaves, seed, gbm["max_rounds"], gbm["early_stopping_rounds"])
        p_raw = m.predict_proba(X_va_p)[:, 1]
        pl = Platt().fit(p_raw, y_va)
        ll = M.summary(y_va, pl.transform(p_raw))["log_loss"]
        candidates.append(
            {
                "name": f"lightgbm_leaves{leaves}",
                "kind": "lightgbm",
                "model": m,
                "platt": pl,
                "val_log_loss": ll,
                "params": {"num_leaves": leaves},
            }
        )
        say(f"[grid] lightgbm leaves={leaves} val_logloss_platt={ll:.5f}")
    best_gbm = min(candidates, key=lambda c: c["val_log_loss"])
    say(f"[challenger] selected on validation: {best_gbm['name']}")

    # Benchmarks (trained on original train, no resampling): LR and RF
    bench: dict[str, Any] = {}
    lr_model = make_linear(q).fit(train[MODEL_FEATURES].to_numpy(dtype=float), y_tr)
    bench["logistic_regression"] = (lr_model, None)
    rf_best: tuple[float, Any, Platt] | None = None
    for msl in gbm["grid"]["rf_min_samples_leaf"]:
        rf = make_rf(q, msl, seed).fit(train[MODEL_FEATURES].to_numpy(dtype=float), y_tr)
        p_raw = rf.predict_proba(val[MODEL_FEATURES].to_numpy(dtype=float))[:, 1]
        pl = Platt().fit(p_raw, y_va)
        ll = M.summary(y_va, pl.transform(p_raw))["log_loss"]
        say(f"[grid] random_forest min_samples_leaf={msl} val_logloss_platt={ll:.5f}")
        if rf_best is None or ll < rf_best[0]:
            rf_best = (ll, rf, pl)
    assert rf_best is not None
    bench["random_forest"] = (rf_best[1], rf_best[2])

    # ---------- 5. freeze challenger, save artifacts ----------
    chal_booster = best_gbm["model"]
    if best_gbm["kind"] == "lightgbm":
        chal_booster_for_save: Any = chal_booster
    else:
        chal_booster_for_save = chal_booster
    artifact = build_artifact(best_gbm["kind"], chal_booster_for_save, MODEL_FEATURES, caps, medians, best_gbm["platt"])
    art_files = artifact.save(ARTIFACTS)
    (ARTIFACTS / "scorecard.json").write_text(
        json.dumps(champion.to_dict(), indent=2, default=_json_default), encoding="utf-8"
    )

    # Round-trip proof: the saved artifact must reproduce the in-memory model exactly.
    reloaded = type(artifact).load(ARTIFACTS)
    chk = test[MODEL_FEATURES].iloc[:500]
    roundtrip_max_abs_diff = float(np.max(np.abs(reloaded.predict_pd(chk) - artifact.predict_pd(chk))))
    say(f"[artifact] round-trip max |diff| on 500 test rows = {roundtrip_max_abs_diff:.2e}")

    # ---------- 6. TEST (read once) ----------
    Xte = test[MODEL_FEATURES]  # superset; each model selects its own columns by name
    preds: dict[str, np.ndarray] = {
        "scorecard_champion": champion.predict_pd(Xte),
        "challenger_" + best_gbm["name"]: artifact.predict_pd(Xte),
    }
    for name, (mdl, pl) in bench.items():
        raw = mdl.predict_proba(Xte.to_numpy(dtype=float))[:, 1]
        preds[name] = pl.transform(raw) if pl is not None else raw
    # Calibration check on the scorecard (not Platt-calibrated: it is a logistic model on WoE)
    summaries = {k: M.summary(y_te, v) for k, v in preds.items()}
    summaries["scorecard_with_age_benchmark"] = M.summary(
        y_te, scorecard_age.predict_pd(test[SCORECARD_FEATURES + PROTECTED])
    )
    val_scorecard_summary = M.summary(y_va, champion.predict_pd(val[SCORECARD_FEATURES]))

    # Bootstrap CIs (AUC, AP) for every test model
    boot = cfg["bootstrap"]
    ci_rows = []
    for k, v in preds.items():
        auc, lo, hi = M.bootstrap_ci(y_te, v, M.auc_fn, boot["n_resamples"], boot["ci"], seed)
        ap, alo, ahi = M.bootstrap_ci(y_te, v, M.ap_fn, boot["n_resamples"], boot["ci"], seed)
        ci_rows.append(
            {
                "model": k,
                "auc": auc,
                "auc_ci_low": lo,
                "auc_ci_high": hi,
                "ap": ap,
                "ap_ci_low": alo,
                "ap_ci_high": ahi,
            }
        )
    ci_df = pd.DataFrame(ci_rows)
    say("[test] models evaluated once; bootstrap CIs computed")

    champ_key = "scorecard_champion"
    chal_key = "challenger_" + best_gbm["name"]
    paired_auc = M.paired_bootstrap(
        y_te, preds[chal_key], preds[champ_key], M.auc_fn, boot["n_resamples"], boot["ci"], seed
    )
    paired_ap = M.paired_bootstrap(
        y_te, preds[chal_key], preds[champ_key], M.ap_fn, boot["n_resamples"], boot["ci"], seed
    )
    age_auc = M.paired_bootstrap(
        y_te,
        scorecard_age.predict_pd(test[SCORECARD_FEATURES + PROTECTED]),
        preds[champ_key],
        M.auc_fn,
        boot["n_resamples"],
        boot["ci"],
        seed,
    )

    # ---------- 7. policy ----------
    gain, loss = pol["gain"], pol["loss"]
    cut = breakeven_pd(gain, loss)
    pd_champ = preds[champ_key]
    pd_val_champ = champion.predict_pd(val[SCORECARD_FEATURES])
    opt_val = optimal_threshold(y_va, pd_val_champ, gain, loss)
    policy_rows = {
        "naive_threshold_0.5": evaluate_threshold(y_te, pd_champ, 0.5, gain, loss),
        "breakeven_cutoff_from_costs": evaluate_threshold(y_te, pd_champ, cut + 1e-12, gain, loss),
        "optimal_on_validation": evaluate_threshold(y_te, pd_champ, opt_val, gain, loss),
    }
    sens = []
    for ratio in cfg_policy_ratios():
        c = breakeven_pd(gain, ratio * gain)
        sens.append(
            {
                "loss_to_gain_ratio": ratio,
                "breakeven_pd": c,
                **evaluate_threshold(y_te, pd_champ, c, gain, ratio * gain),
                "naive_0.5_profit": evaluate_threshold(y_te, pd_champ, 0.5, gain, ratio * gain)["profit_per_applicant"],
            }
        )
    curve = profit_curve(y_te, pd_champ, gain, loss)
    curve_df = pd.DataFrame(curve)

    # ---------- 8. fairness & disparity (age is monitored, never an input) ----------
    approved = pd_champ < cut
    age_te = test["age"].to_numpy()
    protected = age_te >= ECOA_AGE_THRESHOLD
    fairness = {
        "dir_age62_vs_under62": disparate_impact_ratio(approved, protected),
        "matched_risk": matched_risk_gap(age_te, approved, pd_champ),
        "observed_default_rate_62plus": float(y_te[protected].mean()),
        "observed_default_rate_under62": float(y_te[~protected].mean()),
        "age_ablation_auc_cost": age_auc,
        "scorecard_with_age_auc": float(
            roc_auc_score(y_te, scorecard_age.predict_pd(test[SCORECARD_FEATURES + PROTECTED]))
        ),
    }
    age_tbl = age_band_table(age_te, approved, y_te, pd_champ)

    # ---------- 9. stability (train vs test; no time column exists) ----------
    stab_rows = []
    for f in MODEL_FEATURES:
        stab_rows.append(
            {
                "feature": f,
                "psi_train_vs_test": psi(train[f].to_numpy(float), test[f].to_numpy(float)),
            }
        )
    stab = pd.DataFrame(stab_rows)
    score_psi = psi(champion.score(train[MODEL_FEATURES]), champion.score(Xte))
    stability = {
        "score_psi_train_vs_test": score_psi,
        "score_psi_label": psi_label(score_psi),
        "max_feature_psi": float(stab["psi_train_vs_test"].max()),
        "time_based_oot_validation": "NOT POSSIBLE: dataset has no time column",
    }

    # ---------- 10. reason-code faithfulness (counterfactual) ----------
    rng = np.random.default_rng(seed)
    rej_idx = np.where(~approved)[0]
    sample = rng.choice(rej_idx, size=min(2000, len(rej_idx)), replace=False)
    Xs_test = Xte.iloc[sample].reset_index(drop=True)
    codes = champion.reason_codes(Xs_test, k=1)
    flips = 0
    total = 0
    for f in set(c[0]["feature"] for c in codes if c):
        rows = [i for i, c in enumerate(codes) if c and c[0]["feature"] == f]
        bidx = _best_bin_for_feature(champion, f)
        rep = _representative_value(champion, f, train, bidx)
        Xcf = Xs_test.iloc[rows].copy()
        Xcf[f] = rep
        new_pd = champion.predict_pd(Xcf)
        flips += int((new_pd < cut).sum())
        total += len(rows)
    faith = {
        "rejected_sample": int(total),
        "top_reason_counterfactual_flip_rate": flips / max(total, 1),
        "method": "replace top reason feature with its best-scoring training bin value; "
        "count applicants whose PD falls below the break-even cut-off",
    }
    say(f"[reasons] counterfactual flip rate on rejected sample = {faith['top_reason_counterfactual_flip_rate']:.3f}")

    # ---------- 11. calibration tables & figures ----------
    cal_tbl = pd.DataFrame(M.calibration_table(y_te, pd_champ, cfg["calibration"]["n_groups_hl"]))
    cal_tbl.to_csv(REPORTS / "tables" / "champion_calibration_test_deciles.csv", index=False)
    cal_chal = pd.DataFrame(M.calibration_table(y_te, preds[chal_key], cfg["calibration"]["n_groups_hl"]))
    cal_chal.to_csv(REPORTS / "tables" / "challenger_calibration_test_deciles.csv", index=False)
    abl.to_csv(REPORTS / "tables" / "imbalance_ablation_validation.csv", index=False)
    ci_df.to_csv(REPORTS / "tables" / "test_models_with_bootstrap_ci.csv", index=False)
    curve_df.to_csv(REPORTS / "tables" / "profit_curve_test_champion.csv", index=False)
    stab.to_csv(REPORTS / "tables" / "feature_psi_train_vs_test.csv", index=False)
    age_tbl.to_csv(REPORTS / "tables" / "age_band_approval_test.csv", index=False)
    pd.DataFrame(sens).to_csv(REPORTS / "tables" / "policy_cost_ratio_sensitivity.csv", index=False)
    pd.DataFrame(champion.points_table()).to_csv(REPORTS / "tables" / "scorecard_points_table.csv", index=False)
    _figures(y_te, preds, champ_key, chal_key, curve_df, pd_champ, cut)

    # ---------- 12. write metrics & manifest ----------
    result = {
        "project": {"name": "creditrisk", "version": __version__},
        "data": dq,
        "selected": {
            "imbalance_method": selected_method,
            "challenger": best_gbm["name"],
            "challenger_val_log_loss": best_gbm["val_log_loss"],
        },
        "validation_summary_champion": val_scorecard_summary,
        "test_summaries": summaries,
        "test_bootstrap_ci": ci_rows,
        "paired_challenger_minus_champion_auc": paired_auc,
        "paired_challenger_minus_champion_ap": paired_ap,
        "policy": {
            "gain": gain,
            "loss": loss,
            "breakeven_pd": cut,
            "optimal_val_threshold": opt_val,
            "test": policy_rows,
            "cost_ratio_sensitivity": sens,
        },
        "fairness": fairness,
        "stability": stability,
        "reason_code_faithfulness": faith,
        "artifact_round_trip_max_abs_diff": roundtrip_max_abs_diff,
        "artifact_files": art_files,
        "runtime_seconds": round(time.time() - t0, 1),
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
    }
    (REPORTS / "metrics.json").write_text(json.dumps(result, indent=2, default=_json_default), encoding="utf-8")
    manifest = {
        "files": {p.name: _sha(p) for p in sorted(ARTIFACTS.glob("*")) if p.is_file()},
        "selected_challenger": best_gbm["name"],
        "selected_imbalance_method": selected_method,
        "features": MODEL_FEATURES,
        "protected_excluded_from_inputs": PROTECTED,
        "seed": seed,
        "config": cfg,
    }
    (ARTIFACTS / "manifest.json").write_text(json.dumps(manifest, indent=2, default=_json_default), encoding="utf-8")
    from creditrisk.report import write_results_markdown

    write_results_markdown(result, ci_df, abl, sens, stab, age_tbl, cal_tbl)
    say(f"[done] {time.time() - t0:.1f}s")
    return result


def cfg_policy_ratios() -> list[float]:
    from creditrisk.config import load_policy

    return [float(r) for r in load_policy()["cost_ratio_sensitivity"]]


def _best_bin_for_feature(sc: Scorecard, f: str) -> int:
    fb = sc.bins[f]
    j = sc.features.index(f)
    pts = -sc.factor * sc.beta[j] * fb.woe
    return int(np.argmax(pts))


def _representative_value(sc: Scorecard, f: str, train: pd.DataFrame, bidx: int) -> float:
    """A raw feature value that falls into bin `bidx` (NaN if the best bin is 'missing')."""
    fb = sc.bins[f]
    if bidx >= fb.n_regular:
        return float("nan")
    if fb.mode == "exact":
        return float(fb.keys[bidx])
    vals = train[f].to_numpy(dtype=float)
    idx = fb.index(vals)
    in_bin = vals[(idx == bidx) & ~np.isnan(vals)]
    return float(np.median(in_bin)) if len(in_bin) else float("nan")


def _figures(
    y: np.ndarray,
    preds: dict[str, np.ndarray],
    champ: str,
    chal: str,
    curve: pd.DataFrame,
    pd_champ: np.ndarray,
    cut: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    fig_dir = REPORTS / "figures"
    fig, ax = plt.subplots(figsize=(6, 5))
    for k, v in preds.items():
        fpr, tpr, _ = roc_curve(y, v)
        ax.plot(fpr, tpr, label=f"{k} (AUC={roc_auc_score(y, v):.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC on held-out test split (single read)")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(fig_dir / "roc_test.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for k in (champ, chal):
        t = pd.read_csv(
            REPORTS
            / "tables"
            / ("champion_calibration_test_deciles.csv" if k == champ else "challenger_calibration_test_deciles.csv")
        )
        ax.plot(t["mean_predicted_pd"], t["observed_default_rate"], "o-", label=k)
    mx = max(0.3, float(pd_champ.max()) * 0.5)
    ax.plot([0, mx], [0, mx], "k--", lw=0.8, label="perfect calibration")
    ax.set_xlabel("Mean predicted PD (risk decile)")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Calibration by risk decile (test)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "calibration_test.png", dpi=130)
    plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(curve["threshold_pd"], curve["profit_per_applicant"], label="profit per applicant")
    ax1.axvline(cut, color="green", ls="--", label=f"break-even cut-off {cut:.3f}")
    ax1.axvline(0.5, color="red", ls=":", label="naive 0.5 threshold")
    ax1.set_xlabel("Approve if PD below")
    ax1.set_ylabel("Profit per applicant (normalised)")
    ax1.legend(fontsize=7)
    ax1.set_title("Decision profit curve (test, champion PD)")
    fig.tight_layout()
    fig.savefig(fig_dir / "profit_curve_test.png", dpi=130)
    plt.close(fig)


def _fmt(x: float, d: int = 4) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"
