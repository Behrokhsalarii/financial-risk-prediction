"""Decision policy derived from expected profit, not from a fixed 0.5 threshold.

Approve applicant i iff  (1 - PD_i) * gain - PD_i * loss > 0   <=>   PD_i < gain / (gain + loss).
The profit curve over thresholds is reported to show that the analytic cut-off is optimal
under the stated costs, and how it moves when the cost ratio changes.
"""

from __future__ import annotations

import numpy as np

from creditrisk.config import load_policy


def breakeven_pd(gain: float, loss: float) -> float:
    return gain / (gain + loss)


def evaluate_threshold(
    y: np.ndarray, pd_hat: np.ndarray, threshold: float, gain: float, loss: float
) -> dict[str, float]:
    approve = pd_hat < threshold
    n = len(y)
    n_app = int(approve.sum())
    good_approved = int(((y == 0) & approve).sum())
    bad_approved = int(((y == 1) & approve).sum())
    total_bad = int(y.sum())
    profit = (good_approved * gain - bad_approved * loss) / n
    return {
        "threshold_pd": float(threshold),
        "approval_rate": n_app / n,
        "approved_default_rate": bad_approved / n_app if n_app else float("nan"),
        "bad_rejection_rate": (total_bad - bad_approved) / total_bad if total_bad else float("nan"),
        "profit_per_applicant": float(profit),
        "expected_loss_rate_approved": float(pd_hat[approve].mean()) if n_app else float("nan"),
    }


def profit_curve(
    y: np.ndarray, pd_hat: np.ndarray, gain: float, loss: float, grid: np.ndarray | None = None
) -> list[dict[str, float]]:
    grid = np.linspace(0.005, 0.5, 100) if grid is None else grid
    return [evaluate_threshold(y, pd_hat, float(t), gain, loss) for t in grid]


def optimal_threshold(y: np.ndarray, pd_hat: np.ndarray, gain: float, loss: float) -> float:
    grid = np.linspace(0.005, 0.5, 991)
    profits = [evaluate_threshold(y, pd_hat, float(t), gain, loss)["profit_per_applicant"] for t in grid]
    return float(grid[int(np.argmax(profits))])


def policy_config() -> dict[str, float]:
    cfg = load_policy()
    return {"gain": float(cfg["gain_good_approval"]), "loss": float(cfg["loss_bad_approval"])}
