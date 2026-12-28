from __future__ import annotations

import numpy as np
import pandas as pd

from vol_models.config import load_config, resolve_path

COLUMNS = ["open", "high", "low", "close", "adj_close"]


def download_prices(assets: dict[str, dict], start: str, end: str | None = None) -> pd.DataFrame:
    import yfinance as yf

    frames = []
    for key, info in assets.items():
        raw = yf.download(info["ticker"], start=start, end=end, auto_adjust=False, progress=False)
        if raw.empty:
            raise ValueError(f"No prices returned for {info['ticker']}.")
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw = raw.rename(columns=lambda c: c.lower().replace(" ", "_"))[COLUMNS]
        raw.index = pd.DatetimeIndex(raw.index).tz_localize(None).rename("date")
        frames.append(raw.assign(asset=key).reset_index())
    return pd.concat(frames, ignore_index=True)[["asset", "date", *COLUMNS]]


def quality_report(prices: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for asset, df in prices.groupby("asset", sort=False):
        df = df.sort_values("date")
        returns = 100 * np.log(df["adj_close"]).diff()
        rows[asset] = {
            "first": df["date"].min().date(),
            "last": df["date"].max().date(),
            "days": len(df),
            "open_equals_previous_close": (df["open"] == df["close"].shift()).mean(),
            "high_equals_low": int((df["high"] <= df["low"]).sum()),
            "close_outside_range": int(_close_outside_range(df).sum()),
            "zero_returns": int((returns == 0).sum()),
            "largest_abs_return": returns.abs().max(),
        }
    return pd.DataFrame(rows).T


def _close_outside_range(df: pd.DataFrame, tol: float = 1e-6) -> pd.Series:
    return (df["close"] > df["high"] * (1 + tol)) | (df["close"] < df["low"] * (1 - tol))


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    df = prices.dropna(subset=["close", "adj_close"]).copy()
    df = df[(df["close"] > 0) & (df["adj_close"] > 0)]
    df = df.drop_duplicates(["asset", "date"]).sort_values(["asset", "date"])
    # Only the range is discarded when the high or the low is wrong, the return is still valid
    bad_range = (df["high"] <= df["low"]) | (df["low"] <= 0) | _close_outside_range(df)
    df.loc[bad_range, ["high", "low"]] = np.nan
    return df.reset_index(drop=True)


def refresh_snapshot(config: dict | None = None) -> pd.DataFrame:
    config = config or load_config()
    prices = download_prices(config["data"]["assets"], config["data"]["start"], config["data"]["end"])
    path = resolve_path(config["paths"]["snapshot"])
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path, index=False, float_format="%.6g", compression={"method": "gzip", "mtime": 0})
    return prices


def load_snapshot(config: dict | None = None) -> pd.DataFrame:
    config = config or load_config()
    return pd.read_csv(resolve_path(config["paths"]["snapshot"]), parse_dates=["date"])


def load_asset(asset: str, config: dict | None = None) -> pd.DataFrame:
    prices = clean_prices(load_snapshot(config))
    df = prices[prices["asset"] == asset]
    if df.empty:
        raise KeyError(f"Asset {asset!r} is not in the snapshot.")
    return df.drop(columns="asset").set_index("date")


if __name__ == "__main__":
    print(quality_report(refresh_snapshot()).to_string())
