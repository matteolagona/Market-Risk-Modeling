from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter
from scipy.stats import norm, t as student_t

from vol_models.models.diagnostics import autocorrelation

COLORS = {
    "EWMA 0.94": "#7f7f7f", "EWMA ML": "#c7a76c",
    "GARCH-N": "#9ecae1", "GARCH-t": "#1f77b4",
    "GJR-N": "#f4a582", "GJR-t": "#c0392b",
}
SHADE = "#f3dcc0"


def set_style() -> None:
    plt.rcParams.update(
        {"figure.dpi": 120, "font.family": "serif", "axes.grid": True, "grid.alpha": 0.3,
         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False}
    )


def _shade(ax, periods) -> None:
    for start, end in (periods or {}).values():
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color=SHADE, alpha=0.7, lw=0)


def plot_prices_and_returns(prices: pd.Series, returns: pd.Series, periods=None, name: str = ""):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(prices, color="#333333", lw=1)
    axes[0].set_yscale("log")
    axes[0].yaxis.set_major_locator(FixedLocator([1000, 2000, 4000, 8000]))
    axes[0].yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    axes[0].yaxis.set_minor_locator(NullLocator())
    axes[0].set_ylabel("Close (log scale)")
    axes[0].set_title(f"{name}: prices and daily log returns")
    axes[1].plot(returns, color="#1f77b4", lw=0.5)
    axes[1].set_ylabel("Return (%)")
    for ax in axes:
        _shade(ax, periods)
    fig.tight_layout()
    return fig


def plot_autocorrelations(returns: pd.Series, max_lag: int = 60):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    band = 1.96 / np.sqrt(len(returns))
    for ax, values, title in zip(axes, (returns, returns**2), ("Returns", "Squared returns")):
        ax.bar(range(1, max_lag + 1), autocorrelation(values.to_numpy(), max_lag), color="#1f77b4", width=0.7)
        ax.axhspan(-band, band, color="#cccccc", alpha=0.6, lw=0)
        ax.set_title(title)
        ax.set_xlabel("Lag (days)")
    axes[0].set_ylabel("Autocorrelation")
    fig.tight_layout()
    return fig


def plot_return_distribution(returns: pd.Series):
    z = ((returns - returns.mean()) / returns.std()).to_numpy()
    nu, loc, scale = student_t.fit(z)
    grid = np.linspace(-8, 8, 400)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(z, bins=np.linspace(-8, 8, 121), density=True, color="#cccccc", label="Standardised returns")
    ax.plot(grid, norm.pdf(grid), color="#1f77b4", label="Normal")
    ax.plot(grid, student_t.pdf(grid, nu, loc, scale), color="#c0392b", label=f"Student-t, {nu:.1f} degrees of freedom")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1)
    ax.set_xlabel("Standard deviations")
    ax.set_ylabel("Density (log scale)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def plot_leverage_correlation(returns: pd.Series, max_lag: int = 30):
    lags = np.arange(-max_lag, max_lag + 1)
    values = [returns.corr((returns**2).shift(-k)) for k in lags]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(lags, values, color=np.where(lags > 0, "#c0392b", "#9ecae1"), width=0.7)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xlabel("Lag k (days)")
    ax.set_ylabel(r"Correlation of $r_t$ and $r_{t+k}^2$")
    fig.tight_layout()
    return fig


def plot_volatility_paths(volatility: pd.DataFrame, realised: pd.Series | None = None, periods=None):
    fig, axes = plt.subplots(volatility.shape[1], 1, figsize=(10, 2.1 * volatility.shape[1]), sharex=True, sharey=True)
    for ax, name in zip(np.atleast_1d(axes), volatility):
        _shade(ax, periods)
        if realised is not None:
            ax.plot(realised.reindex(volatility.index), color="#b8b8b8", lw=0.8, label="Realised, 5 days")
        ax.plot(volatility[name], color=COLORS.get(name), lw=0.9, label=name)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100]))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.legend(ncols=2, fontsize=8, loc="lower right", bbox_to_anchor=(1, 0.97), borderaxespad=0)
    fig.supylabel("Annualised volatility (%, log scale)", fontsize=10)
    fig.tight_layout()
    return fig


def plot_news_impact(results: dict, h: float, max_shock: float = 6.0):
    shocks = np.linspace(-max_shock, max_shock, 241)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name, result in results.items():
        ax.plot(shocks, np.sqrt(252 * result.news_impact(shocks, h)), color=COLORS.get(name), lw=2, label=name)
    ax.set_xlabel("Return shock today (%)")
    ax.set_ylabel("Volatility tomorrow (annualised, %)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_loss_differences(differences: dict[str, pd.DataFrame], reference: str):
    fig, axes = plt.subplots(1, len(differences), figsize=(10, 4), sharey=True)
    for ax, (proxy, table) in zip(np.atleast_1d(axes), differences.items()):
        width = 0.8 / len(table)
        for i, (name, row) in enumerate(table.iterrows()):
            ax.bar(np.arange(len(row)) + (i - (len(table) - 1) / 2) * width, row, width, color=COLORS.get(name), label=name)
        ax.axhline(0, color="black", lw=0.7)
        ax.set_xticks(range(table.shape[1]), [f"{h} day" + ("s" if h > 1 else "") for h in table.columns])
        ax.set_title(proxy[0].upper() + proxy[1:])
    np.atleast_1d(axes)[0].set_ylabel(f"QLIKE minus the one of {reference}")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=len(labels), loc="lower center", fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def plot_cumulative_differences(differences: pd.DataFrame, periods=None, ylabel="Cumulative QLIKE difference"):
    fig, ax = plt.subplots(figsize=(10, 4))
    _shade(ax, periods)
    for name, color in zip(differences, ("#1f77b4", "#c0392b", "#7f7f7f")):
        ax.plot(differences[name].cumsum(), lw=1.2, color=color, label=name)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    return fig


def plot_stress_panels(volatility: pd.DataFrame, realised: pd.Series, periods, before: int = 15, after: int = 90):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4))
    calendar = volatility.index
    for ax, (period, (start, _)) in zip(axes.flat, periods.items()):
        first = calendar.searchsorted(pd.Timestamp(start))
        window = calendar[max(first - before, 0) : first + after]
        days = np.arange(len(window)) - min(before, first)
        ax.bar(days, realised.reindex(window), color="#dddddd", width=1.0, label="Realised")
        for name in volatility:
            ax.plot(days, volatility[name].reindex(window), color=COLORS.get(name), lw=1.6, label=name)
        ax.axvline(0, color="black", lw=0.7, ls=":")
        ax.set_title(f"{period} ({pd.Timestamp(start):%b %Y})", fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel("Annualised volatility (%)")
    for ax in axes[1]:
        ax.set_xlabel("Trading days from the start")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=len(labels), loc="lower center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def plot_shock_responses(responses: dict[str, np.ndarray]):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    styles = {}
    for label, values in responses.items():
        name = label.split(",")[0]
        styles[name] = "--" if name in styles else "-"
        ax.plot(values, color=COLORS.get(name), ls=styles[name], lw=2, label=label)
    ax.set_xlabel("Days after the shock")
    ax.set_ylabel(r"Additional daily variance (%$^2$)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig
