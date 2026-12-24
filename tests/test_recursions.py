import numpy as np
import pytest

from vol_models.models.recursions import backcast, ewma_variance, garch_variance


def explicit_recursion(e, omega, alpha, gamma, beta, h0):
    h = [omega + (alpha + 0.5 * gamma + beta) * h0]
    for x in e:
        h.append(omega + (alpha + gamma * (x < 0)) * x**2 + beta * h[-1])
    return np.array(h)


@pytest.mark.parametrize("params", [(0.02, 0.1, 0.0, 0.88), (0.02, 0.01, 0.18, 0.87), (0.5, 0.2, -0.1, 0.0)])
def test_filter_matches_explicit_loop(params):
    e = np.random.default_rng(3).standard_normal(500)
    np.testing.assert_allclose(garch_variance(e, *params, 1.3), explicit_recursion(e, *params, 1.3), rtol=1e-12)


def test_ewma_weights():
    r = np.array([1.0, -2.0, 3.0])
    h = ewma_variance(r, 0.9, 4.0)
    assert h[0] == pytest.approx(4.0)
    assert h[-1] == pytest.approx(0.1 * (9 + 0.9 * 4 + 0.81 * 1) + 0.729 * 4.0)


def test_variance_only_depends_on_the_past():
    e = np.random.default_rng(4).standard_normal(200)
    changed = e.copy()
    changed[150:] *= 10
    a = garch_variance(e, 0.02, 0.05, 0.1, 0.88, 1.0)
    b = garch_variance(changed, 0.02, 0.05, 0.1, 0.88, 1.0)
    np.testing.assert_array_equal(a[:151], b[:151])
    assert np.all(a[151:] != b[151:])


def test_backcast_constant_series():
    assert backcast(np.full(200, 2.0)) == pytest.approx(4.0)
