from __future__ import annotations

import numpy as np
import pandas as pd

from vol_models.evaluation.comparison import diebold_mariano, mincer_zarnowitz
from vol_models.evaluation.losses import loss_frame


def loss_table(run, proxy: str, loss: str) -> pd.DataFrame:
    return pd.DataFrame(
        {h: loss_frame(run.target(proxy, h), f, loss).mean() for h, f in run.forecasts.items()}
    ).rename_axis(columns="horizon")


def pairwise_tests(run, pairs: list[tuple[str, str]], proxies=None, losses=("QLIKE", "MSE")) -> pd.DataFrame:
    rows = []
    for proxy in proxies or run.proxies:
        for loss in losses:
            for h, forecasts in run.forecasts.items():
                frame = loss_frame(run.target(proxy, h), forecasts, loss)
                for a, b in pairs:
                    result = diebold_mariano(frame[a], frame[b], h)
                    rows.append(
                        {"proxy": proxy, "loss": loss, "horizon": h, "pair": f"{a} vs {b}",
                         "difference": result["mean_difference"], "DM": result["stat"], "p_value": result["p_value"]}
                    )
    return pd.DataFrame(rows).set_index(["proxy", "loss", "horizon", "pair"])


def mincer_zarnowitz_table(run, proxy: str, horizon: int) -> pd.DataFrame:
    target = run.target(proxy, horizon).rename("_target")
    joined = run.forecasts[horizon].join(target, how="inner").dropna()
    return pd.DataFrame(
        {name: mincer_zarnowitz(joined["_target"], joined[name], horizon) for name in run.forecasts[horizon]}
    ).T


def model_table(results: dict) -> pd.DataFrame:
    rows = {}
    for name, result in results.items():
        params = getattr(result, "params", None)
        rows[name] = {
            "log-likelihood": result.loglik,
            "BIC": result.bic,
            "persistence": result.persistence,
            "half-life (days)": result.half_life,
            "long-run volatility (%)": np.sqrt(252 * result.unconditional_variance) if params else np.nan,
        }
    return pd.DataFrame(rows).T


def robustness_table(runs: dict, pairs: list[tuple[str, str]], proxy: str, loss: str = "QLIKE") -> pd.DataFrame:
    frames = {}
    for label, run in runs.items():
        table = pairwise_tests(run, pairs, proxies=[proxy], losses=(loss,)).droplevel(["proxy", "loss"])
        frames[label] = table[["difference", "p_value"]].unstack("horizon").swaplevel(axis=1).sort_index(axis=1)
    return pd.concat(frames, names=["sample"]).swaplevel().sort_index(level="pair", sort_remaining=False)
