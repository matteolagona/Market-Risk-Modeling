from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_forecasts(
    returns: pd.Series,
    models: dict,
    window: int,
    refit_every: int,
    horizons: list[int],
    expanding: bool = False,
) -> tuple[dict[int, pd.DataFrame], dict[str, pd.DataFrame]]:
    values = returns.to_numpy(dtype=float)
    n = len(values)
    if n < window:
        raise ValueError(f"{n} returns are not enough for a window of {window}.")
    origins = np.arange(window - 1, n)
    forecasts = {h: pd.DataFrame(index=returns.index[origins], columns=models, dtype=float) for h in horizons}
    parameters = {name: [] for name in models}

    for name, model in models.items():
        previous = None
        for first in range(window - 1, n, refit_every):
            begin = 0 if expanding else first - window + 1
            fitted = model.fit(values[begin : first + 1], start=previous)
            previous = fitted
            last = min(first + refit_every, n)
            # The parameters stay fixed until the next estimation, only the variance is updated
            h_next = fitted.filter(values[begin:last])[first - begin + 1 :]
            rows = slice(first - window + 1, last - window + 1)
            for h in horizons:
                column = forecasts[h].columns.get_loc(name)
                forecasts[h].iloc[rows, column] = fitted.aggregate(h_next, h)
            parameters[name].append(_parameters(fitted, returns.index[first]))
    return forecasts, {k: pd.DataFrame(v).set_index("date") for k, v in parameters.items()}


def _parameters(fitted, date) -> dict:
    row = {"date": date, "persistence": fitted.persistence}
    if hasattr(fitted, "params"):
        row.update(fitted.params, converged=fitted.converged)
    else:
        row["lambda"] = fitted.lam
    return row
