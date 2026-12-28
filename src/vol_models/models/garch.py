from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from vol_models.models.likelihood import normal_loglik, student_t_loglik
from vol_models.models.recursions import backcast, garch_variance

MAX_PERSISTENCE = 0.9999
PENALTY = 1e10


@dataclass
class GARCH:
    asymmetric: bool = False
    dist: str = "normal"
    name: str = "GARCH"

    def __post_init__(self):
        if self.dist not in ("normal", "t"):
            raise ValueError("dist must be 'normal' or 't'")

    @property
    def param_names(self) -> list[str]:
        names = ["mu", "omega", "alpha"]
        names += ["gamma"] if self.asymmetric else []
        names += ["beta"]
        names += ["nu"] if self.dist == "t" else []
        return names

    def unpack(self, theta: np.ndarray) -> dict[str, float]:
        params = dict(zip(self.param_names, map(float, theta)))
        params.setdefault("gamma", 0.0)
        return params

    def loglik_terms(self, theta: np.ndarray, returns: np.ndarray, h0: float) -> np.ndarray:
        p = self.unpack(theta)
        residuals = returns - p["mu"]
        h = garch_variance(residuals, p["omega"], p["alpha"], p["gamma"], p["beta"], h0)[:-1]
        if np.any(h <= 0) or not np.all(np.isfinite(h)):
            return np.full(len(returns), -PENALTY / len(returns))
        if self.dist == "t":
            return student_t_loglik(residuals, h, p["nu"])
        return normal_loglik(residuals, h)

    def _starting_values(self, returns: np.ndarray) -> list[np.ndarray]:
        variance = returns.var()
        starts = []
        for arch, beta in ((0.10, 0.88), (0.05, 0.93), (0.15, 0.75)):
            values = {
                "mu": returns.mean(),
                "omega": variance * (1 - arch - beta),
                "alpha": 0.3 * arch if self.asymmetric else arch,
                "gamma": 1.4 * arch,
                "beta": beta,
                "nu": 8.0,
            }
            starts.append(np.array([values[k] for k in self.param_names]))
        return starts

    def fit(self, returns: np.ndarray, start: "GARCHResult | None" = None) -> "GARCHResult":
        returns = np.asarray(returns, dtype=float)
        variance = returns.var()
        h0 = backcast(returns - returns.mean())
        bounds_by_name = {
            "mu": (-10 * np.sqrt(variance), 10 * np.sqrt(variance)),
            "omega": (1e-8 * variance, 10 * variance),
            "alpha": (0.0, 1.0),
            "gamma": (-1.0, 2.0),
            "beta": (0.0, 1.0),
            "nu": (2.05, 200.0),
        }
        bounds = [bounds_by_name[k] for k in self.param_names]
        index = {k: i for i, k in enumerate(self.param_names)}

        def persistence(theta):
            gamma = theta[index["gamma"]] if self.asymmetric else 0.0
            return theta[index["alpha"]] + 0.5 * gamma + theta[index["beta"]]

        constraints = [{"type": "ineq", "fun": lambda x: MAX_PERSISTENCE - persistence(x)}]
        if self.asymmetric:
            constraints.append(
                {"type": "ineq", "fun": lambda x: x[index["alpha"]] + x[index["gamma"]]}
            )

        def objective(theta):
            value = -self.loglik_terms(theta, returns, h0).mean()
            return value if np.isfinite(value) else PENALTY

        starts = self._starting_values(returns)
        if start is not None:
            starts = [start.theta, starts[0]]
        best = None
        for x0 in starts:
            res = minimize(
                objective, x0, method="SLSQP", bounds=bounds, constraints=constraints,
                options={"ftol": 1e-10, "maxiter": 500},
            )
            if np.isfinite(res.fun) and persistence(res.x) < 1 and (best is None or res.fun < best.fun):
                best = res
        if best is None:
            raise RuntimeError(f"{self.name} did not converge.")
        return GARCHResult(self, best.x, returns, h0, bool(best.success))


@dataclass
class GARCHResult:
    model: GARCH
    theta: np.ndarray
    returns: np.ndarray
    h0: float
    converged: bool
    params: dict[str, float] = field(init=False)

    def __post_init__(self):
        self.params = self.model.unpack(self.theta)

    @property
    def name(self) -> str:
        return self.model.name

    @property
    def loglik(self) -> float:
        return float(self.model.loglik_terms(self.theta, self.returns, self.h0).sum())

    @property
    def bic(self) -> float:
        return -2 * self.loglik + len(self.theta) * np.log(len(self.returns))

    @property
    def persistence(self) -> float:
        p = self.params
        return p["alpha"] + 0.5 * p["gamma"] + p["beta"]

    @property
    def half_life(self) -> float:
        return float(np.log(0.5) / np.log(self.persistence))

    @property
    def unconditional_variance(self) -> float:
        return self.params["omega"] / (1 - self.persistence)

    def filter(self, returns: np.ndarray) -> np.ndarray:
        p = self.params
        residuals = np.asarray(returns, dtype=float) - p["mu"]
        return garch_variance(
            residuals, p["omega"], p["alpha"], p["gamma"], p["beta"], backcast(residuals)
        )

    @property
    def conditional_variance(self) -> np.ndarray:
        p = self.params
        return garch_variance(
            self.returns - p["mu"], p["omega"], p["alpha"], p["gamma"], p["beta"], self.h0
        )[:-1]

    @property
    def standardised_residuals(self) -> np.ndarray:
        return (self.returns - self.params["mu"]) / np.sqrt(self.conditional_variance)

    def aggregate(self, h_next: np.ndarray, horizon: int) -> np.ndarray:
        phi, long_run = self.persistence, self.unconditional_variance
        return horizon * long_run + (np.asarray(h_next) - long_run) * (1 - phi**horizon) / (1 - phi)

    def news_impact(self, shocks: np.ndarray, h: float) -> np.ndarray:
        p, shocks = self.params, np.asarray(shocks, dtype=float)
        return p["omega"] + p["beta"] * h + (p["alpha"] + p["gamma"] * (shocks < 0)) * shocks**2

    def covariance(self, robust: bool = True) -> np.ndarray:
        n, k = len(self.returns), len(self.theta)
        steps = np.maximum(np.abs(self.theta), 1e-2) * 1e-4

        def terms(theta):
            return self.model.loglik_terms(theta, self.returns, self.h0)

        eye = np.diag(steps)
        scores = np.column_stack(
            [(terms(self.theta + eye[i]) - terms(self.theta - eye[i])) / (2 * steps[i]) for i in range(k)]
        )
        hessian = np.empty((k, k))
        for i in range(k):
            for j in range(i, k):
                value = (
                    terms(self.theta + eye[i] + eye[j]).sum()
                    - terms(self.theta + eye[i] - eye[j]).sum()
                    - terms(self.theta - eye[i] + eye[j]).sum()
                    + terms(self.theta - eye[i] - eye[j]).sum()
                ) / (4 * steps[i] * steps[j])
                hessian[i, j] = hessian[j, i] = value
        bread = np.linalg.inv(-hessian / n)
        if not robust:
            return bread / n
        return bread @ (scores.T @ scores / n) @ bread / n

    def summary(self) -> pd.DataFrame:
        robust = np.sqrt(np.diag(self.covariance()))
        z = self.theta / robust
        return pd.DataFrame(
            {"estimate": self.theta, "robust_se": robust, "z": z, "p_value": 2 * norm.sf(np.abs(z))},
            index=self.model.param_names,
        )
