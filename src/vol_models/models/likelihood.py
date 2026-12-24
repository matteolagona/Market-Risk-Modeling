from __future__ import annotations

import numpy as np
from scipy.special import gammaln


def normal_loglik(residuals: np.ndarray, h: np.ndarray) -> np.ndarray:
    return -0.5 * (np.log(2 * np.pi) + np.log(h) + residuals**2 / h)


def student_t_loglik(residuals: np.ndarray, h: np.ndarray, nu: float) -> np.ndarray:
    # Student-t rescaled to have unit variance, so that h is the conditional variance
    constant = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
    return constant - 0.5 * np.log(h) - (nu + 1) / 2 * np.log1p(residuals**2 / (h * (nu - 2)))
