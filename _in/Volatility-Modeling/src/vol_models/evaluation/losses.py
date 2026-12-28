from __future__ import annotations

import numpy as np
import pandas as pd


def qlike(realised, forecast):
    return np.log(forecast) + realised / forecast


def squared_error(realised, forecast):
    return (realised - forecast) ** 2


LOSSES = {"QLIKE": qlike, "MSE": squared_error}


def loss_frame(realised: pd.Series, forecasts: pd.DataFrame, loss: str) -> pd.DataFrame:
    joined = forecasts.join(realised.rename("_realised"), how="inner").dropna()
    target = joined.pop("_realised")
    return joined.apply(lambda f: LOSSES[loss](target, f))
