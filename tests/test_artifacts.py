"""Artifact tests: the saved model must be the selected model (audit F-03)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from creditrisk.calibration import Platt
from creditrisk.data import MODEL_FEATURES, clean, split
from creditrisk.models import ChallengerArtifact, build_artifact, fit_xgb, make_preprocessor


def test_xgboost_artifact_round_trip(synth, tmp_path):
    cleaned, _ = clean(synth)
    tr, va, te = split(cleaned, seed=5)
    prep = make_preprocessor(0.995).fit(tr[MODEL_FEATURES].to_numpy(float))
    Xtr = prep.transform(tr[MODEL_FEATURES].to_numpy(float))
    Xva = prep.transform(va[MODEL_FEATURES].to_numpy(float))
    m = fit_xgb(
        Xtr,
        tr["SeriousDlqin2yrs"].to_numpy(),
        Xva,
        va["SeriousDlqin2yrs"].to_numpy(),
        max_depth=3,
        seed=0,
        rounds=50,
        patience=10,
    )
    raw_va = m.predict_proba(Xva)[:, 1]
    pl = Platt().fit(raw_va, va["SeriousDlqin2yrs"].to_numpy())
    art = build_artifact("xgboost", m, MODEL_FEATURES, prep.steps[0][1].caps_, prep.steps[1][1].statistics_, pl)
    art.save(tmp_path)
    loaded = ChallengerArtifact.load(tmp_path)
    X = te[MODEL_FEATURES].iloc[:300]
    np.testing.assert_allclose(art.predict_pd(X), loaded.predict_pd(X), atol=1e-6)
    meta = json.loads((tmp_path / "challenger_meta.json").read_text())
    assert meta["features"] == MODEL_FEATURES
    assert "pickle" not in json.dumps(meta)


def test_no_pickle_in_package():
    """Pickle executes arbitrary code on load (audit F-33). Only JSON/native formats are used."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "src"
    banned = re.compile(
        r"^\s*(import pickle|from pickle|import joblib|joblib\.(dump|load)|pickle\.(dump|load))",
        re.M,
    )
    for f in root.rglob("*.py"):
        assert not banned.search(f.read_text()), f


def test_trained_artifacts_are_consistent_if_present():
    import hashlib
    from pathlib import Path

    art = Path(__file__).resolve().parents[1] / "artifacts"
    if not (art / "manifest.json").exists():
        pytest.skip("run `make train` first")
    manifest = json.loads((art / "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((art / name).read_bytes()).hexdigest() == digest, name
    assert manifest["protected_excluded_from_inputs"] == ["age"]
    assert "age" not in manifest["features"]
