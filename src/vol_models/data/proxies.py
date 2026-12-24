from __future__ import annotations

import numpy as np
import pandas as pd


def log_returns(prices: pd.DataFrame) -> pd.Series:
    return (100 * np.log(prices["adj_close"]).diff()).dropna().rename("return")


def parkinson_variance(prices: pd.DataFrame) -> pd.Series:
    log_range = 100 * np.log(prices["high"] / prices["low"])
    return (log_range**2 / (4 * np.log(2))).rename("parkinson")


def scale_to_close_to_close(range_var: pd.Series, returns: pd.Series, min_obs: int = 250) -> pd.Series:
    # The ratio of day t only uses the days before t
    both = pd.concat([range_var, returns**2], axis=1, keys=["range", "squared"]).dropna()
    totals = both.expanding(min_obs).sum().shift(1)
    return (both["range"] * totals["squared"] / totals["range"]).rename("parkinson_scaled")


def forward_sum(daily: pd.Series, horizon: int) -> pd.Series:
    return daily.rolling(horizon).sum().shift(-horizon)
