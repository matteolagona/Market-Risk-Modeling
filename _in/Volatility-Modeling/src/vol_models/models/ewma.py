from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from vol_models.models.likelihood import normal_loglik
from vol_models.models.recursions import backcast, ewma_variance


@dataclass
class EWMA:
    lam: float | None = None
    name: str = "EWMA"

    def fit(self, returns: np.ndarray, start: "EWMAResult | None" = None) -> "EWMAResult":
        returns = np.asarray(returns, dtype=float)
        lam, free = self.lam, self.lam is None
        if free:
            lam = float(
                minimize_scalar(
                    lambda x: -_loglik(returns, x), bounds=(0.70, 0.999), method="bounded"
                ).x
            )
        return EWMAResult(self.name, lam, returns, int(free))


def _loglik(returns: np.ndarray, lam: float) -> float:
    h = ewma_variance(returns, lam, backcast(returns))[:-1]
    return float(normal_loglik(returns, h).sum())


@dataclass
class EWMAResult:
    name: str
    lam: float
    returns: np.ndarray
    n_params: int = 0

    @property
    def bic(self) -> float:
        return -2 * self.loglik + self.n_params * np.log(len(self.returns))

    @property
    def loglik(self) -> float:
        return _loglik(self.returns, self.lam)

    @property
    def persistence(self) -> float:
        return 1.0

    @property
    def half_life(self) -> float:
        return np.inf

    def filter(self, returns: np.ndarray) -> np.ndarray:
        returns = np.asarray(returns, dtype=float)
        return ewma_variance(returns, self.lam, backcast(returns))

    @property
    def conditional_variance(self) -> np.ndarray:
        return self.filter(self.returns)[:-1]

    @property
    def standardised_residuals(self) -> np.ndarray:
        return self.returns / np.sqrt(self.conditional_variance)

    def aggregate(self, h_next: np.ndarray, horizon: int) -> np.ndarray:
        return horizon * np.asarray(h_next, dtype=float)

    def news_impact(self, shocks: np.ndarray, h: float) -> np.ndarray:
        return self.lam * h + (1 - self.lam) * np.asarray(shocks) ** 2
