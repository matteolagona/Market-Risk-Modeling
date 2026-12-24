from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm


def hac_lags(n: int, horizon: int) -> int:
    return horizon - 1 + int(np.floor(4 * (n / 100) ** (2 / 9)))


def newey_west(x: np.ndarray, lags: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x.reshape(len(x), -1)
    cov = x.T @ x
    for k in range(1, min(lags, len(x) - 1) + 1):
        gamma = x[k:].T @ x[:-k]
        cov += (1 - k / (lags + 1)) * (gamma + gamma.T)
    return cov / len(x)


def diebold_mariano(loss_a, loss_b, horizon: int = 1, lags: int | None = None) -> dict[str, float]:
    # Negative statistic when model a has the lower loss
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    n = len(d)
    lags = hac_lags(n, horizon) if lags is None else lags
    variance = newey_west(d - d.mean(), lags)[0, 0] / n
    stat = d.mean() / np.sqrt(variance)
    return {"mean_difference": float(d.mean()), "stat": float(stat), "p_value": float(2 * norm.sf(abs(stat)))}


def dm_matrix(losses: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = losses.columns
    stats = pd.DataFrame(np.nan, index=names, columns=names)
    p_values = stats.copy()
    for a in names:
        for b in names:
            if a != b:
                result = diebold_mariano(losses[a], losses[b], horizon)
                stats.loc[a, b], p_values.loc[a, b] = result["stat"], result["p_value"]
    return stats, p_values


def mincer_zarnowitz(realised, forecast, horizon: int = 1) -> dict[str, float]:
    y = np.asarray(realised, dtype=float)
    x = np.column_stack([np.ones(len(y)), np.asarray(forecast, dtype=float)])
    xtx_inv = np.linalg.inv(x.T @ x)
    coef = xtx_inv @ x.T @ y
    errors = y - x @ coef
    scores = x * errors[:, None]
    cov = xtx_inv @ (newey_west(scores, hac_lags(len(y), horizon)) * len(y)) @ xtx_inv
    gap = coef - np.array([0.0, 1.0])
    wald = gap @ np.linalg.solve(cov, gap)
    return {
        "intercept": float(coef[0]),
        "intercept_se": float(np.sqrt(cov[0, 0])),
        "slope": float(coef[1]),
        "slope_se": float(np.sqrt(cov[1, 1])),
        "R2": float(1 - errors @ errors / np.sum((y - y.mean()) ** 2)),
        "wald_p": float(chi2.sf(wald, 2)),
    }
