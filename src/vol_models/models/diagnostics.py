from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2, jarque_bera, kurtosis, skew


def autocorrelation(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = np.asarray(x, dtype=float) - np.mean(x)
    denominator = x @ x
    return np.array([x[k:] @ x[:-k] / denominator for k in range(1, max_lag + 1)])


def ljung_box(x: np.ndarray, lags: int = 10) -> tuple[float, float]:
    n = len(x)
    rho = autocorrelation(x, lags)
    stat = n * (n + 2) * np.sum(rho**2 / (n - np.arange(1, lags + 1)))
    return float(stat), float(chi2.sf(stat, lags))


def arch_lm(residuals: np.ndarray, lags: int = 10) -> tuple[float, float]:
    squared = np.asarray(residuals, dtype=float) ** 2
    y = squared[lags:]
    x = np.column_stack([np.ones(len(y))] + [squared[lags - k : -k] for k in range(1, lags + 1)])
    fitted = x @ np.linalg.lstsq(x, y, rcond=None)[0]
    r2 = 1 - np.sum((y - fitted) ** 2) / np.sum((y - y.mean()) ** 2)
    stat = len(y) * r2
    return float(stat), float(chi2.sf(stat, lags))


def sign_bias(z: np.ndarray) -> tuple[float, float]:
    # t statistic of the squared residual on a dummy for a negative residual the day before
    z = np.asarray(z, dtype=float)
    y, x = z[1:] ** 2, np.column_stack([np.ones(len(z) - 1), z[:-1] < 0]).astype(float)
    xtx_inv = np.linalg.inv(x.T @ x)
    coef = xtx_inv @ x.T @ y
    errors = y - x @ coef
    cov = xtx_inv @ (x.T * errors**2) @ x @ xtx_inv
    stat = coef[1] / np.sqrt(cov[1, 1])
    return float(stat), float(chi2.sf(stat**2, 1))


def residual_diagnostics(results: dict, lags: int = 10) -> pd.DataFrame:
    rows = {}
    for name, result in results.items():
        z = result.standardised_residuals
        rows[name] = {
            "skewness": skew(z),
            "kurtosis": kurtosis(z, fisher=False),
            "LB z": ljung_box(z, lags)[1],
            "LB z^2": ljung_box(z**2, lags)[1],
            "ARCH-LM": arch_lm(z, lags)[1],
            "sign bias t": sign_bias(z)[0],
            "sign bias p": sign_bias(z)[1],
        }
    return pd.DataFrame(rows).T


def descriptive_statistics(returns: pd.Series, lags: int = 10) -> pd.Series:
    jb = jarque_bera(returns)
    return pd.Series(
        {
            "observations": len(returns),
            "annualised mean": 252 * returns.mean(),
            "annualised volatility": np.sqrt(252) * returns.std(),
            "skewness": skew(returns),
            "kurtosis": kurtosis(returns, fisher=False),
            "Jarque-Bera": jb.statistic,
            "LB returns": ljung_box(returns.values, lags)[0],
            "LB squared": ljung_box(returns.values**2, lags)[0],
        }
    )
