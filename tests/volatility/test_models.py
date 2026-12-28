import numpy as np
import pytest
from scipy.integrate import quad

from tests.volatility.conftest import simulate_gjr
from vol_models.models.ewma import EWMA
from vol_models.models.garch import GARCH
from vol_models.models.likelihood import normal_loglik, student_t_loglik


def test_student_t_density_is_standardised():
    def density(x):
        return np.exp(student_t_loglik(np.array([x]), np.array([2.5]), 5.0))[0]

    assert quad(density, -np.inf, np.inf)[0] == pytest.approx(1.0, abs=1e-6)
    assert quad(lambda x: x**2 * density(x), -np.inf, np.inf)[0] == pytest.approx(2.5, rel=1e-4)


def test_student_t_converges_to_normal():
    e, h = np.array([-1.0, 0.3, 2.0]), np.array([1.0, 0.5, 2.0])
    np.testing.assert_allclose(student_t_loglik(e, h, 1e6), normal_loglik(e, h), atol=1e-4)


def test_garch_recovers_parameters(garch_returns):
    result = GARCH(False, "normal").fit(garch_returns)
    assert result.converged
    for name, true in {"mu": 0.05, "omega": 0.05, "alpha": 0.08, "beta": 0.90}.items():
        row = result.summary().loc[name]
        assert abs(row["estimate"] - true) < 3.5 * row["robust_se"]
    assert result.params["beta"] == pytest.approx(0.90, abs=0.02)


def test_gjr_t_recovers_parameters(gjr_t_returns):
    result = GARCH(True, "t").fit(gjr_t_returns)
    truth = {"omega": 0.05, "alpha": 0.03, "gamma": 0.12, "beta": 0.88, "nu": 7}
    for name, true in truth.items():
        row = result.summary().loc[name]
        assert abs(row["estimate"] - true) < 3.5 * row["robust_se"]
    assert result.params["gamma"] == pytest.approx(0.12, abs=0.03)


def test_garch_is_nested_in_gjr(gjr_t_returns):
    sample = gjr_t_returns[:4000]
    assert GARCH(True, "normal").fit(sample).loglik > GARCH(False, "normal").fit(sample).loglik


def test_estimated_ewma_beats_neighbours(garch_returns):
    sample = garch_returns[:3000]
    best = EWMA().fit(sample)
    for step in (-0.01, 0.01):
        assert best.loglik > EWMA(lam=best.lam + step).fit(sample).loglik


@pytest.mark.parametrize("horizon", [1, 5, 22])
def test_aggregate_matches_iteration(gjr_t_returns, horizon):
    result = GARCH(True, "normal").fit(gjr_t_returns[:3000])
    h, total = 3.7, 0.0
    for _ in range(horizon):
        total += h
        h = result.params["omega"] + result.persistence * h
    assert result.aggregate(np.array([3.7]), horizon)[0] == pytest.approx(total, rel=1e-9)


def test_aggregate_matches_simulation():
    omega, alpha, gamma, beta, h1 = 0.05, 0.03, 0.12, 0.88, 4.0
    result = GARCH(True, "normal").fit(simulate_gjr(1500, omega, alpha, gamma, beta, seed=5))
    p = result.params
    rng = np.random.default_rng(6)
    h, total = np.full(200_000, h1), 0.0
    for _ in range(10):
        e = np.sqrt(h) * rng.standard_normal(len(h))
        total += np.mean(e**2)
        h = p["omega"] + (p["alpha"] + p["gamma"] * (e < 0)) * e**2 + p["beta"] * h
    assert result.aggregate(np.array([h1]), 10)[0] == pytest.approx(total, rel=0.015)


def test_news_impact_asymmetry(gjr_t_returns):
    result = GARCH(True, "t").fit(gjr_t_returns[:4000])
    down, up = result.news_impact(np.array([-2.0, 2.0]), 1.0)
    assert down - up == pytest.approx(4 * result.params["gamma"])


@pytest.mark.parametrize("asymmetric", [False, True])
@pytest.mark.parametrize("dist", ["normal", "t"])
def test_against_arch_package(gjr_t_returns, asymmetric, dist):
    arch = pytest.importorskip("arch")
    sample = gjr_t_returns[:4000]
    ours = GARCH(asymmetric, dist).fit(sample)
    theirs = arch.arch_model(sample, p=1, o=int(asymmetric), q=1, dist=dist).fit(disp="off")
    assert ours.loglik == pytest.approx(theirs.loglikelihood, abs=0.01)
    np.testing.assert_allclose(ours.theta, theirs.params.to_numpy(), atol=2e-3, rtol=2e-2)
    np.testing.assert_allclose(ours.summary()["robust_se"], theirs.std_err.to_numpy(), rtol=0.05)
