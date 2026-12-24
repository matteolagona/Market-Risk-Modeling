from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import pandas as pd

from vol_models.config import load_config, resolve_path
from vol_models.data.loader import load_asset
from vol_models.data.proxies import (
    forward_sum,
    log_returns,
    parkinson_variance,
    scale_to_close_to_close,
)
from vol_models.forecasting.rolling import rolling_forecasts
from vol_models.models.factory import build_models


@dataclass
class ForecastRun:
    returns: pd.Series
    proxies: dict[str, pd.Series]
    forecasts: dict[int, pd.DataFrame]
    parameters: dict[str, pd.DataFrame]

    def target(self, proxy: str, horizon: int) -> pd.Series:
        return forward_sum(self.proxies[proxy], horizon)


def market_series(asset: str, config: dict) -> tuple[pd.Series, dict[str, pd.Series]]:
    prices = load_asset(asset, config)
    returns = log_returns(prices)
    parkinson = scale_to_close_to_close(
        parkinson_variance(prices), returns, config["forecast"]["parkinson_min_obs"]
    )
    return returns, {"squared return": returns**2, "Parkinson": parkinson}


def run_forecasts(asset: str, config: dict | None = None, **overrides) -> ForecastRun:
    config = config or load_config()
    settings = {**config["forecast"], **overrides}
    returns, proxies = market_series(asset, config)

    cache = resolve_path(config["paths"]["processed"]) / f"{asset}_{_key(config, settings)}.pkl"
    if cache.exists():
        forecasts, parameters = pd.read_pickle(cache)
    else:
        forecasts, parameters = rolling_forecasts(
            returns,
            build_models(config["models"]["specs"]),
            window=settings["window"],
            refit_every=settings["refit_every"],
            horizons=settings["horizons"],
            expanding=settings.get("expanding", False),
        )
        cache.parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle((forecasts, parameters), cache)
    return ForecastRun(returns, proxies, forecasts, parameters)


def _key(config: dict, settings: dict) -> str:
    # A change in the settings or in the data gives a new file instead of an outdated result
    digest = hashlib.sha256(resolve_path(config["paths"]["snapshot"]).read_bytes())
    digest.update(json.dumps([config["models"]["specs"], settings], sort_keys=True).encode())
    return digest.hexdigest()[:12]
