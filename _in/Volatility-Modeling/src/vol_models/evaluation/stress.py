from __future__ import annotations

import numpy as np
import pandas as pd

from vol_models.evaluation.comparison import diebold_mariano


def period_labels(index: pd.DatetimeIndex, periods: dict[str, list[str]], other: str = "Other days") -> pd.Series:
    labels = pd.Series(other, index=index)
    for name, (start, end) in periods.items():
        labels.loc[pd.Timestamp(start) : pd.Timestamp(end)] = name
    return labels


def target_dates(frame: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    # One-day forecasts are indexed by the day they are made, here by the day they refer to
    positions = calendar.get_indexer(frame.index) + 1
    keep = positions < len(calendar)
    out = frame[keep].copy()
    out.index = calendar[positions[keep]]
    return out


def mean_by_period(frame: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    grouped = frame.groupby(labels.reindex(frame.index)).mean()
    return grouped.reindex([p for p in labels.unique() if p in grouped.index])


def dm_by_period(losses: pd.DataFrame, labels: pd.Series, a: str, b: str) -> pd.DataFrame:
    rows = {}
    for period, group in losses.groupby(labels.reindex(losses.index)):
        rows[period] = {"days": len(group), **diebold_mariano(group[a], group[b])}
    return pd.DataFrame(rows).T.reindex([p for p in labels.unique() if p in rows])


def reaction_table(
    volatility: pd.DataFrame, periods: dict[str, list[str]], before: int = 22, after: int = 126
) -> pd.DataFrame:
    rows = []
    calendar = volatility.index
    for period, (start, _) in periods.items():
        first = calendar.searchsorted(pd.Timestamp(start))
        for name in volatility:
            series = volatility[name].to_numpy()
            base = series[first - before : first].mean()
            path = series[first : first + after]
            peak = int(path.argmax())
            doubled = np.flatnonzero(path >= 2 * base)
            half = np.flatnonzero(series[first + peak :] <= base + 0.5 * (path[peak] - base))
            rows.append(
                {"period": period, "model": name, "before": base, "peak": path[peak],
                 "peak_date": calendar[first + peak].date(),
                 "days_to_double": doubled[0] if len(doubled) else np.nan,
                 "days_to_half": half[0] if len(half) else np.nan}
            )
    return pd.DataFrame(rows).set_index(["period", "model"])


def shock_response(result, shock: float, h: float, days: int) -> np.ndarray:
    # Expected variance after a single shock, relative to the path without it
    no_news = result.news_impact(np.array([0.0]), h)[0]
    first = result.news_impact(np.array([shock]), h)[0] - no_news
    return first * result.persistence ** np.arange(days)
