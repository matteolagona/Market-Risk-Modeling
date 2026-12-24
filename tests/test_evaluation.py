import numpy as np
import pandas as pd
import pytest

from vol_models.evaluation.comparison import diebold_mariano, mincer_zarnowitz, newey_west
from vol_models.evaluation.losses import loss_frame, qlike, squared_error
from vol_models.evaluation.stress import mean_by_period, period_labels, reaction_table, shock_response, target_dates
from vol_models.models.ewma import EWMA


def test_losses_are_minimised_by_the_true_variance():
    # The proxy is noisy but unbiased, as a squared return
    realised = 2.0 * np.random.default_rng(0).standard_normal(400_000) ** 2
    grid = np.array([1.0, 1.5, 2.0, 2.5, 3.0])
    for loss in (qlike, squared_error):
        assert grid[np.argmin([loss(realised, f).mean() for f in grid])] == 2.0


def test_newey_west_known_case():
    x = np.array([1.0, -1.0, 2.0, -2.0])
    expected = (10 + 2 * 0.5 * (-1 - 2 - 4)) / 4
    assert newey_west(x, 1)[0, 0] == pytest.approx(expected)


def test_dm_without_lags_is_a_t_statistic():
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal(300) + 0.2, rng.standard_normal(300)
    d = a - b
    result = diebold_mariano(a, b, lags=0)
    assert result["stat"] == pytest.approx(d.mean() / (d.std() / np.sqrt(300)))
    assert diebold_mariano(b, a, lags=0)["stat"] == pytest.approx(-result["stat"])


@pytest.mark.parametrize("horizon", [1, 5])
def test_dm_size_under_the_null(horizon):
    rng = np.random.default_rng(2)
    rejections = []
    for _ in range(1000):
        noise = rng.standard_normal(1000 + horizon - 1)
        d = np.convolve(noise, np.ones(horizon), mode="valid")
        rejections.append(diebold_mariano(d, np.zeros_like(d), horizon)["p_value"] < 0.05)
    assert 0.03 < np.mean(rejections) < 0.08


def test_mincer_zarnowitz_recovers_line():
    rng = np.random.default_rng(3)
    x = rng.gamma(4, 0.5, 20_000)
    result = mincer_zarnowitz(0.5 + 0.7 * x + 0.1 * rng.standard_normal(len(x)), x)
    assert result["intercept"] == pytest.approx(0.5, abs=0.01)
    assert result["slope"] == pytest.approx(0.7, abs=0.01)
    assert result["wald_p"] < 1e-6


def test_loss_frame_aligns_dates():
    dates = pd.bdate_range("2020-01-01", periods=3)
    forecasts = pd.DataFrame({"m": [1.0, 2.0, 3.0]}, index=dates)
    out = loss_frame(pd.Series([2.0, 2.0], index=dates[:2]), forecasts, "MSE")
    assert out["m"].tolist() == [1.0, 0.0]


def test_target_dates_moves_one_day():
    dates = pd.bdate_range("2020-01-01", periods=3)
    out = target_dates(pd.DataFrame({"m": [1.0, 2.0, 3.0]}, index=dates), dates)
    assert out.index.equals(dates[1:]) and out["m"].tolist() == [1.0, 2.0]


def test_period_means():
    dates = pd.bdate_range("2020-01-01", periods=4)
    labels = period_labels(dates, {"crisis": [str(dates[2].date()), str(dates[3].date())]})
    out = mean_by_period(pd.DataFrame({"m": [1.0, 3.0, 10.0, 20.0]}, index=dates), labels)
    assert out.loc["Other days", "m"] == 2.0 and out.loc["crisis", "m"] == 15.0


def test_reaction_table_known_path():
    path = np.r_[np.full(30, 10.0), 15, 25, 40, 30, 24, 12, np.full(20, 10.0)]
    dates = pd.bdate_range("2020-01-01", periods=len(path))
    row = reaction_table(pd.DataFrame({"m": path}, index=dates), {"x": [str(dates[30].date()), ""]}).iloc[0]
    assert (row["before"], row["peak"], row["days_to_double"], row["days_to_half"]) == (10.0, 40.0, 1, 2)


def test_shock_response_of_ewma_does_not_decay():
    result = EWMA(lam=0.94).fit(np.ones(100))
    np.testing.assert_allclose(shock_response(result, -3.0, 1.0, 5), 0.06 * 9)
