import numpy as np
import pandas as pd
import pytest

from vol_models.config import load_config
from vol_models.data.loader import clean_prices, load_asset
from vol_models.data.proxies import forward_sum, parkinson_variance, scale_to_close_to_close


@pytest.fixture
def raw_prices():
    return pd.DataFrame(
        {"asset": "x", "date": pd.bdate_range("2020-01-01", periods=5),
         "open": 100.0, "high": [101, 102, 100, 103, 101.0], "low": [99, 98, 100, 100, 99.0],
         "close": [100, 101, 100, 99, np.nan], "adj_close": [100, 101, 100, 99, np.nan]}
    )


def test_clean_prices_discards_only_the_range(raw_prices):
    df = clean_prices(raw_prices)
    assert len(df) == 4
    assert df["high"].isna().tolist() == [False, False, True, True]
    assert df["close"].notna().all()


def test_parkinson_is_unbiased_for_brownian_motion():
    rng = np.random.default_rng(0)
    steps = 0.01 / np.sqrt(2000) * rng.standard_normal((3000, 2000))
    paths = np.concatenate([np.zeros((3000, 1)), steps.cumsum(axis=1)], axis=1)
    prices = pd.DataFrame({"high": np.exp(paths.max(axis=1)), "low": np.exp(paths.min(axis=1))})
    assert parkinson_variance(prices).mean() == pytest.approx(1.0, rel=0.06)


def test_scaling_does_not_use_the_future():
    rng = np.random.default_rng(1)
    returns = pd.Series(rng.standard_normal(600))
    range_var = pd.Series(0.6 * rng.chisquare(3, 600) / 3)
    base = scale_to_close_to_close(range_var, returns)
    changed = returns.copy()
    changed.iloc[400:] *= 5
    after = scale_to_close_to_close(range_var, changed)
    pd.testing.assert_series_equal(base.iloc[:401], after.iloc[:401])
    assert base.iloc[:250].isna().all()
    assert base.iloc[401] != after.iloc[401]


def test_forward_sum():
    assert forward_sum(pd.Series([1.0, 2, 3, 4, 5]), 2).tolist()[:3] == [5.0, 7.0, 9.0]


def test_snapshot_is_complete():
    config = load_config()
    for asset in config["data"]["assets"]:
        prices = load_asset(asset, config)
        assert prices.index.is_monotonic_increasing and prices.index.is_unique
        assert len(prices) > 5000
        assert np.log(prices["adj_close"]).diff().abs().max() < 0.15
