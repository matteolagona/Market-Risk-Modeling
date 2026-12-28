import numpy as np
import pytest

from vol_models.models.diagnostics import arch_lm, ljung_box, sign_bias


@pytest.mark.parametrize("test", [ljung_box, arch_lm, sign_bias])
def test_size_on_white_noise(test):
    samples = np.random.default_rng(0).standard_normal((1000, 1000))
    rejections = np.mean([test(x)[1] < 0.05 for x in samples])
    assert 0.03 < rejections < 0.07


def test_garch_effects_are_detected(garch_returns, gjr_t_returns):
    assert arch_lm(garch_returns)[1] < 1e-6
    assert ljung_box(garch_returns**2)[1] < 1e-6
    assert sign_bias(gjr_t_returns / gjr_t_returns.std())[0] > 2


def test_against_statsmodels():
    diagnostic = pytest.importorskip("statsmodels.stats.diagnostic")
    x = np.random.default_rng(1).standard_t(5, 800)
    expected = diagnostic.acorr_ljungbox(x, lags=[10])
    assert ljung_box(x, 10)[0] == pytest.approx(expected["lb_stat"].iloc[0])
    assert arch_lm(x, 10)[0] == pytest.approx(diagnostic.het_arch(x, nlags=10)[0])
