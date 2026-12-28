from __future__ import annotations

import numpy as np
from scipy.signal import lfilter


def backcast(residuals: np.ndarray, decay: float = 0.94, n: int = 75) -> float:
    n = min(n, len(residuals))
    weights = decay ** np.arange(n)
    return float(weights @ residuals[:n] ** 2 / weights.sum())


def garch_variance(
    residuals: np.ndarray, omega: float, alpha: float, gamma: float, beta: float, h0: float
) -> np.ndarray:
    # Returns n + 1 values, the last one is the forecast for the day after the sample
    arch_term = (alpha + gamma * (residuals < 0)) * residuals**2
    presample = (alpha + 0.5 * gamma) * h0
    inputs = omega + np.concatenate(([presample], arch_term))
    h, _ = lfilter([1.0], [1.0, -beta], inputs, zi=[beta * h0])
    return h


def ewma_variance(returns: np.ndarray, lam: float, h0: float) -> np.ndarray:
    return garch_variance(returns, 0.0, 1.0 - lam, 0.0, lam, h0)
