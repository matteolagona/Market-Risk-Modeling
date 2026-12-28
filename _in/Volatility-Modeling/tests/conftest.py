import numpy as np
import pandas as pd
import pytest


def simulate_gjr(n, omega, alpha, gamma, beta, mu=0.0, nu=None, seed=0, burn=1000):
    rng = np.random.default_rng(seed)
    total = n + burn
    z = rng.standard_normal(total) if nu is None else rng.standard_t(nu, total) * np.sqrt((nu - 2) / nu)
    h = omega / (1 - alpha - 0.5 * gamma - beta)
    r = np.empty(total)
    for t in range(total):
        e = np.sqrt(h) * z[t]
        r[t] = mu + e
        h = omega + (alpha + gamma * (e < 0)) * e**2 + beta * h
    return r[burn:]


@pytest.fixture(scope="session")
def garch_returns():
    return simulate_gjr(20000, 0.05, 0.08, 0.0, 0.90, mu=0.05, seed=1)


@pytest.fixture(scope="session")
def gjr_t_returns():
    return simulate_gjr(20000, 0.05, 0.03, 0.12, 0.88, mu=0.05, nu=7, seed=2)


@pytest.fixture(scope="session")
def return_series(gjr_t_returns):
    values = gjr_t_returns[:900]
    return pd.Series(values, index=pd.bdate_range("2010-01-01", periods=len(values)))
