import numpy as np
import pandas as pd
import pytest

from vol_models.forecasting.rolling import rolling_forecasts
from vol_models.models.ewma import EWMA
from vol_models.models.garch import GARCH

MODELS = {"EWMA": EWMA(lam=0.94, name="EWMA"), "GJR": GARCH(True, "normal", "GJR")}
SETTINGS = {"window": 500, "refit_every": 40, "horizons": [1, 5]}


@pytest.fixture(scope="module")
def forecasts(return_series):
    return rolling_forecasts(return_series, MODELS, **SETTINGS)[0]


def test_every_origin_has_a_forecast(forecasts, return_series):
    for frame in forecasts.values():
        assert frame.index.equals(return_series.index[499:])
        assert frame.notna().all().all() and (frame > 0).all().all()


def test_no_look_ahead(forecasts, return_series):
    cut = 700
    changed = return_series.copy()
    changed.iloc[cut + 1 :] *= -4
    for h, frame in rolling_forecasts(changed, MODELS, **SETTINGS)[0].items():
        date = return_series.index[cut]
        pd.testing.assert_frame_equal(frame.loc[:date], forecasts[h].loc[:date])
        assert (frame.iloc[cut - 499 + 1] != forecasts[h].iloc[cut - 499 + 1]).all()


def test_refit_matches_direct_estimation(forecasts, return_series):
    position = 499 + 2 * SETTINGS["refit_every"]
    sample = return_series.to_numpy()[position - 499 : position + 1]
    direct = MODELS["GJR"].fit(sample)
    expected = direct.aggregate(direct.filter(sample)[-1], 5)
    assert forecasts[5]["GJR"].iloc[position - 499] == pytest.approx(expected, rel=2e-3)


def test_ewma_is_flat_in_the_horizon(forecasts):
    np.testing.assert_allclose(forecasts[5]["EWMA"], 5 * forecasts[1]["EWMA"])
