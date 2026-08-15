"""Chart rendering. Matplotlib only — no browser, no JS, no server.

Every chart is written to a file and the path returned; nothing is displayed interactively,
so the same code works in a notebook, a terminal, and an unattended ``watch`` loop.

Charts produced
---------------
:func:`plot_exposure_profile`
    Signed exposure by strike with spot, zero-gamma and the walls marked. The core view.
:func:`plot_exposure_heatmap`
    ``strike × expiry`` matrix — shows *when* the exposure expires, not just where it sits.
:func:`plot_charm_decay`
    Projected daily and cumulative mechanical flow, with expiration dates marked.
:func:`plot_vanna_scenarios`
    Hedge flow across the IV-shock ladder, repriced vs. linear estimate.
:func:`plot_term_structure`
    ATM IV by DTE with the VIX expiration and OpEx dates marked.
:func:`plot_level_history`
    Spot against the migrating zero-gamma level and walls over time (needs a store).

Design choices: dark background by default (these get read on trading screens), signed
values coloured consistently across every chart (green == dealer buying / long gamma, red ==
selling / short gamma), and dollar axes in billions with explicit unit labels, because an
unlabelled "58,365" is worse than useless.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # headless: must be set before pyplot is imported
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis import AnalysisResult
from .expirations import expiration_calendar
from .logging_setup import get_logger

__all__ = [
    "DARK",
    "LIGHT",
    "ChartTheme",
    "plot_charm_decay",
    "plot_exposure_heatmap",
    "plot_exposure_profile",
    "plot_level_history",
    "plot_term_structure",
    "plot_vanna_scenarios",
    "render_all",
]

log = get_logger(__name__)

METRIC_LABELS = {
    "gex": ("Gamma exposure (GEX)", "$bn of dealer delta per 1% move in spot"),
    "vex": ("Vanna exposure (VEX)", "$bn of dealer delta per 1 vol point of IV"),
    "chex": ("Charm exposure (CHEX)", "$bn of dealer delta per calendar day"),
    "dex": ("Delta exposure (DEX)", "$bn of dealer delta"),
}


class ChartTheme:
    """Colour and style bundle."""

    def __init__(
        self,
        *,
        background: str,
        foreground: str,
        grid: str,
        positive: str,
        negative: str,
        accent: str,
        muted: str,
        cmap: str,
    ) -> None:
        self.background = background
        self.foreground = foreground
        self.grid = grid
        self.positive = positive
        self.negative = negative
        self.accent = accent
        self.muted = muted
        self.cmap = cmap

    def apply(self, fig: Any, axes: Any) -> None:
        fig.patch.set_facecolor(self.background)
        for ax in np.atleast_1d(axes).ravel():
            ax.set_facecolor(self.background)
            ax.tick_params(colors=self.foreground, labelsize=9)
            for spine in ax.spines.values():
                spine.set_color(self.grid)
            ax.grid(True, color=self.grid, alpha=0.35, linewidth=0.6)
            ax.xaxis.label.set_color(self.foreground)
            ax.yaxis.label.set_color(self.foreground)
            ax.title.set_color(self.foreground)


DARK = ChartTheme(
    background="#0f1116",
    foreground="#e6e6e6",
    grid="#2a2f3a",
    positive="#3ddc84",
    negative="#ff5c5c",
    accent="#4da3ff",
    muted="#8b93a7",
    cmap="RdYlGn",
)

LIGHT = ChartTheme(
    background="#ffffff",
    foreground="#1a1a1a",
    grid="#d8dce3",
    positive="#0f9d58",
    negative="#d93025",
    accent="#1a73e8",
    muted="#6b7280",
    cmap="RdYlGn",
)


def _theme(name: str) -> ChartTheme:
    return LIGHT if str(name).lower() == "light" else DARK


def _save(fig: Any, path: Path, dpi: int, theme: ChartTheme) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, facecolor=theme.background, bbox_inches="tight")
    plt.close(fig)
    log.debug("wrote chart %s", path)
    return path


def _bn(values: Any) -> Any:
    """Scale dollars to billions for display."""
    return np.asarray(values, dtype=np.float64) / 1e9


def plot_exposure_profile(
    result: AnalysisResult,
    metric: str = "gex",
    *,
    out_dir: Path = Path("output"),
    theme: str = "dark",
    dpi: int = 140,
    strike_window: float = 0.08,
    filename: Optional[str] = None,
) -> Path:
    """Signed exposure by strike, with spot and key levels annotated."""
    th = _theme(theme)
    metric = metric.lower()
    title, ylabel = METRIC_LABELS.get(metric, (metric.upper(), "$bn"))

    by_strike = result.report.by_strike
    lo = result.spot * (1 - strike_window)
    hi = result.spot * (1 + strike_window)
    view = by_strike.loc[(by_strike.index >= lo) & (by_strike.index <= hi)]
    if view.empty:
        view = by_strike

    strikes = np.asarray(view.index, dtype=np.float64)
    values = _bn(view[metric].to_numpy())
    colors = [th.positive if v >= 0 else th.negative for v in values]

    width = max((strikes[1] - strikes[0]) * 0.8, 1.0) if strikes.size > 1 else 5.0
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.bar(strikes, values, width=width, color=colors, alpha=0.85, linewidth=0)
    ax.axhline(0, color=th.foreground, linewidth=0.8, alpha=0.6)

    ax.axvline(result.spot, color=th.accent, linewidth=1.8, label=f"spot {result.spot:,.0f}")
    lv = result.levels
    for level, label, style in (
        (lv.zero_gamma, "zero gamma", "--"),
        (lv.call_wall, "call wall", ":"),
        (lv.put_wall, "put wall", ":"),
    ):
        if level is not None and lo <= level <= hi:
            ax.axvline(
                level,
                color=th.muted,
                linewidth=1.3,
                linestyle=style,
                label=f"{label} {level:,.0f}",
            )

    ax.set_title(
        f"{result.underlying} — {title} by strike   "
        f"({result.as_of:%Y-%m-%d %H:%M} UTC, {result.snapshot.source}, "
        f"net {result.report.totals[metric] / 1e9:+,.1f}bn)",
        fontsize=12,
        loc="left",
    )
    ax.set_xlabel("Strike")
    ax.set_ylabel(ylabel)
    legend = ax.legend(loc="best", framealpha=0.2, fontsize=8)
    for text in legend.get_texts():
        text.set_color(th.foreground)
    th.apply(fig, ax)

    name = filename or f"{result.underlying}_{metric}_profile.png"
    return _save(fig, Path(out_dir) / name, dpi, th)


def plot_exposure_heatmap(
    result: AnalysisResult,
    metric: str = "gex",
    *,
    out_dir: Path = Path("output"),
    theme: str = "dark",
    dpi: int = 140,
    strike_window: float = 0.06,
    max_expiries: int = 12,
    filename: Optional[str] = None,
) -> Path:
    """``strike × expiry`` exposure heatmap — where the exposure sits *and* when it expires."""
    th = _theme(theme)
    metric = metric.lower()
    title, cbar_label = METRIC_LABELS.get(metric, (metric.upper(), "$bn"))

    grid = result.report.grid(metric)
    lo, hi = result.spot * (1 - strike_window), result.spot * (1 + strike_window)
    grid = grid.loc[(grid.index >= lo) & (grid.index <= hi)]
    if grid.empty:
        grid = result.report.grid(metric)
    grid = grid.iloc[:, :max_expiries]

    matrix = _bn(grid.to_numpy())
    limit = float(np.nanmax(np.abs(matrix))) or 1.0

    fig, ax = plt.subplots(figsize=(13, 7))
    # shading="auto" lets matplotlib treat the coordinates as cell centres, so the arrays
    # do not need the +1 edge padding that shading="flat" demands.
    mesh = ax.pcolormesh(
        np.arange(grid.shape[1]),
        np.asarray(grid.index, dtype=np.float64),
        matrix,
        cmap=th.cmap,
        vmin=-limit,
        vmax=limit,
        shading="auto",
    )
    ax.set_xticks(np.arange(grid.shape[1]))
    ax.set_xticklabels([str(c) for c in grid.columns], rotation=45, ha="right", fontsize=8)
    ax.axhline(result.spot, color=th.accent, linewidth=1.8, label=f"spot {result.spot:,.0f}")
    if result.levels.zero_gamma is not None:
        ax.axhline(
            result.levels.zero_gamma,
            color=th.foreground,
            linestyle="--",
            linewidth=1.2,
            label=f"zero gamma {result.levels.zero_gamma:,.0f}",
        )

    cbar = fig.colorbar(mesh, ax=ax, pad=0.01)
    cbar.set_label(cbar_label, color=th.foreground, fontsize=9)
    cbar.ax.tick_params(colors=th.foreground, labelsize=8)
    if cbar.outline is not None:
        # matplotlib's stubs type `Colorbar.outline` as the Spine class, not an instance.
        cbar.outline.set_edgecolor(th.grid)  # type: ignore[operator]

    ax.set_title(
        f"{result.underlying} — {title} by strike and expiry ({result.as_of:%Y-%m-%d %H:%M} UTC)",
        fontsize=12,
        loc="left",
    )
    ax.set_xlabel("Expiry")
    ax.set_ylabel("Strike")
    legend = ax.legend(loc="upper right", framealpha=0.2, fontsize=8)
    for text in legend.get_texts():
        text.set_color(th.foreground)
    th.apply(fig, ax)

    name = filename or f"{result.underlying}_{metric}_heatmap.png"
    return _save(fig, Path(out_dir) / name, dpi, th)


def plot_charm_decay(
    result: AnalysisResult,
    *,
    out_dir: Path = Path("output"),
    theme: str = "dark",
    dpi: int = 140,
    filename: Optional[str] = None,
) -> Optional[Path]:
    """Daily and cumulative charm flow, with expiration events marked."""
    if result.charm is None or result.charm.frame.empty:
        return None
    th = _theme(theme)
    frame = result.charm.frame

    dates = [pd.Timestamp(d) for d in frame["date"]]
    daily = _bn(frame["daily_flow"].to_numpy())
    cumulative = _bn(frame["cumulative_flow"].to_numpy())
    colors = [th.positive if v >= 0 else th.negative for v in daily]
    alphas = [1.0 if t else 0.4 for t in frame["is_trading_day"]]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    bars = ax1.bar(dates, daily, color=colors, width=0.7, linewidth=0)
    for bar, alpha in zip(bars, alphas):
        bar.set_alpha(alpha)
    ax1.axhline(0, color=th.foreground, linewidth=0.8, alpha=0.6)
    ax1.set_ylabel("$bn per day")
    ax1.set_title(
        f"{result.underlying} — projected mechanical dealer flow from time decay alone "
        f"(spot and IV held fixed at {result.spot:,.0f})",
        fontsize=12,
        loc="left",
    )

    ax2.plot(dates, cumulative, color=th.accent, linewidth=2.0, marker="o", markersize=3.5)
    ax2.axhline(0, color=th.foreground, linewidth=0.8, alpha=0.6)
    ax2.set_ylabel("cumulative $bn")
    ax2.set_xlabel("Date (faded bars are non-trading days; that decay is re-hedged next session)")

    start = min(frame["date"])
    end = max(frame["date"])
    for event in expiration_calendar(start, end):
        for ax in (ax1, ax2):
            ax.axvline(pd.Timestamp(event.date), color=th.muted, linestyle="--", linewidth=1.2)
        ax1.annotate(
            "VIX exp" if event.kind == "vix_monthly" else "OpEx",
            xy=(pd.Timestamp(event.date), ax1.get_ylim()[1]),
            xytext=(3, -12),
            textcoords="offset points",
            color=th.muted,
            fontsize=8,
        )

    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))  # type: ignore[no-untyped-call]
    fig.autofmt_xdate(rotation=45)
    th.apply(fig, np.array([ax1, ax2]))

    name = filename or f"{result.underlying}_charm_decay.png"
    return _save(fig, Path(out_dir) / name, dpi, th)


def plot_vanna_scenarios(
    result: AnalysisResult,
    *,
    out_dir: Path = Path("output"),
    theme: str = "dark",
    dpi: int = 140,
    filename: Optional[str] = None,
) -> Optional[Path]:
    """Dealer hedge flow across the IV shock ladder: repriced vs. linear estimate."""
    if result.vanna is None or result.vanna.frame.empty:
        return None
    th = _theme(theme)
    frame = result.vanna.frame

    shifts = frame["iv_shift_points"].to_numpy(dtype=np.float64)
    flows = _bn(frame["hedge_flow"].to_numpy())
    linear = _bn(frame["linear_estimate"].to_numpy())
    colors = [th.positive if v >= 0 else th.negative for v in flows]

    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.bar(shifts, flows, width=0.55, color=colors, alpha=0.85, linewidth=0, label="repriced")
    ax.plot(
        shifts,
        linear,
        color=th.accent,
        linewidth=1.6,
        linestyle="--",
        marker="o",
        markersize=3.5,
        label="linear (-VEX × Δσ)",
    )
    ax.axhline(0, color=th.foreground, linewidth=0.8, alpha=0.6)
    ax.axvline(0, color=th.muted, linewidth=0.8, alpha=0.5)

    ax.set_title(
        f"{result.underlying} — dealer hedge flow vs. parallel IV shift "
        f"(net VEX {result.vanna.net_vex / 1e9:+,.1f}bn per vol point)",
        fontsize=12,
        loc="left",
    )
    ax.set_xlabel("IV shift (vol points) — negative is vol compression")
    ax.set_ylabel("$bn dealer flow (+ buying / − selling)")
    legend = ax.legend(loc="best", framealpha=0.2, fontsize=9)
    for text in legend.get_texts():
        text.set_color(th.foreground)
    th.apply(fig, ax)

    name = filename or f"{result.underlying}_vanna_scenarios.png"
    return _save(fig, Path(out_dir) / name, dpi, th)


def plot_term_structure(
    result: AnalysisResult,
    *,
    out_dir: Path = Path("output"),
    theme: str = "dark",
    dpi: int = 140,
    filename: Optional[str] = None,
) -> Optional[Path]:
    """ATM IV by days-to-expiry, with VIX expiration and OpEx marked."""
    points = result.term.points
    if not points:
        return None
    th = _theme(theme)

    dtes = [p.dte for p in points]
    ivs = [p.atm_iv * 100.0 for p in points]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(dtes, ivs, color=th.accent, linewidth=2.0, marker="o", markersize=4)
    ax.fill_between(dtes, ivs, min(ivs), color=th.accent, alpha=0.12)

    if result.term.vix_spot:
        ax.axhline(
            result.term.vix_spot,
            color=th.muted,
            linestyle="-.",
            linewidth=1.3,
            label=f"VIX {result.term.vix_spot:.2f}",
        )

    today = result.snapshot.trade_date()
    for event in expiration_calendar(today, today + dt.timedelta(days=max(dtes) if dtes else 30)):
        offset = (event.date - today).days
        ax.axvline(offset, color=th.muted, linestyle="--", linewidth=1.1)
        ax.annotate(
            "VIX exp" if event.kind == "vix_monthly" else "OpEx",
            xy=(offset, max(ivs)),
            xytext=(3, -10),
            textcoords="offset points",
            color=th.muted,
            fontsize=8,
        )

    ax.set_title(
        f"{result.underlying} — ATM implied volatility term structure "
        f"({result.term.shape}, {result.term.slope:+.2f} vol pts front-to-second)"
        if result.term.slope is not None
        else f"{result.underlying} — ATM implied volatility term structure",
        fontsize=12,
        loc="left",
    )
    ax.set_xlabel("Days to expiry")
    ax.set_ylabel("ATM implied vol (%)")
    if result.term.vix_spot:
        legend = ax.legend(loc="best", framealpha=0.2, fontsize=9)
        for text in legend.get_texts():
            text.set_color(th.foreground)
    th.apply(fig, ax)

    name = filename or f"{result.underlying}_term_structure.png"
    return _save(fig, Path(out_dir) / name, dpi, th)


def plot_level_history(
    history: pd.DataFrame,
    underlying: str,
    *,
    out_dir: Path = Path("output"),
    theme: str = "dark",
    dpi: int = 140,
    filename: Optional[str] = None,
) -> Optional[Path]:
    """Spot vs. the migrating zero-gamma level and walls, from stored metric history.

    ``history`` comes from :meth:`~dealerflow.store.SnapshotStore.metric_history` with
    ``["spot", "zero_gamma", "call_wall", "put_wall", "net_gex"]``.
    """
    if history is None or history.empty or "as_of" not in history.columns:
        return None
    th = _theme(theme)
    frame = history.copy()
    frame["as_of"] = pd.to_datetime(frame["as_of"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["as_of"]).sort_values("as_of")
    if frame.empty:
        return None

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )

    if "spot" in frame:
        ax1.plot(
            frame["as_of"],
            pd.to_numeric(frame["spot"], errors="coerce"),
            color=th.accent,
            linewidth=2.0,
            label="spot",
        )
    for col, color, style in (
        ("zero_gamma", th.foreground, "--"),
        ("call_wall", th.positive, ":"),
        ("put_wall", th.negative, ":"),
    ):
        if col in frame:
            series = pd.to_numeric(frame[col], errors="coerce")
            if series.notna().any():
                ax1.plot(
                    frame["as_of"],
                    series,
                    color=color,
                    linestyle=style,
                    linewidth=1.4,
                    label=col.replace("_", " "),
                )
    ax1.set_ylabel("Index level")
    ax1.set_title(f"{underlying} — spot vs. structural levels over time", fontsize=12, loc="left")
    legend = ax1.legend(loc="best", framealpha=0.2, fontsize=8)
    for text in legend.get_texts():
        text.set_color(th.foreground)

    if "net_gex" in frame:
        gex = pd.to_numeric(frame["net_gex"], errors="coerce") / 1e9
        ax2.fill_between(frame["as_of"], gex, 0, where=gex >= 0, color=th.positive, alpha=0.55)
        ax2.fill_between(frame["as_of"], gex, 0, where=gex < 0, color=th.negative, alpha=0.55)
        ax2.axhline(0, color=th.foreground, linewidth=0.8, alpha=0.6)
        ax2.set_ylabel("net GEX ($bn/1%)")
    ax2.set_xlabel("Time (UTC)")
    fig.autofmt_xdate(rotation=45)
    th.apply(fig, np.array([ax1, ax2]))

    name = filename or f"{underlying}_level_history.png"
    return _save(fig, Path(out_dir) / name, dpi, th)


def plot_strategy_payoff(
    candidate: Any,
    result: AnalysisResult,
    *,
    out_dir: Path = Path("output"),
    theme: str = "dark",
    dpi: int = 140,
    window: float = 0.10,
    filename: Optional[str] = None,
) -> Optional[Path]:
    """Payoff diagram for a candidate structure, with the flow levels overlaid.

    The point of drawing the flow levels on the payoff curve is to make the *interaction*
    visible: whether the breakevens sit inside or outside the walls, and which side of the
    zero-gamma level the profitable region falls on. A payoff diagram without that context tells
    you what the structure does, not whether the structure agrees with the analysis.

    Evaluated at the structure's nearest expiry. For a calendar, the still-live back leg is
    valued with Black-Scholes at today's implied volatility, so treat the curve as indicative
    (the ``notes`` on the candidate say so too).
    """
    from .strategy import payoff_curve

    th = _theme(theme)
    spot = result.spot
    spots = np.linspace(spot * (1 - window), spot * (1 + window), 601)
    pnl = payoff_curve(
        candidate,
        spots,
        rate=result.report.config.rate,
        div_yield=result.report.config.div_yield,
    )

    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.plot(spots, pnl, color=th.accent, linewidth=2.0)
    ax.fill_between(spots, pnl, 0, where=list(pnl >= 0), color=th.positive, alpha=0.20)
    ax.fill_between(spots, pnl, 0, where=list(pnl < 0), color=th.negative, alpha=0.20)
    ax.axhline(0, color=th.foreground, linewidth=0.9, alpha=0.7)

    ax.axvline(spot, color=th.accent, linewidth=1.8, label=f"spot {spot:,.0f}")
    lv = result.levels
    for level, label, style in (
        (lv.zero_gamma, "zero gamma", "--"),
        (lv.call_wall, "call wall", ":"),
        (lv.put_wall, "put wall", ":"),
    ):
        if level is not None and spots[0] <= level <= spots[-1]:
            ax.axvline(
                level, color=th.muted, linewidth=1.3, linestyle=style, label=f"{label} {level:,.0f}"
            )

    for breakeven in candidate.breakevens:
        if spots[0] <= breakeven <= spots[-1]:
            ax.plot([breakeven], [0], marker="o", markersize=7, color=th.foreground, zorder=5)
            ax.annotate(
                f"BE {breakeven:,.0f}",
                xy=(breakeven, 0),
                xytext=(0, 14),
                textcoords="offset points",
                ha="center",
                color=th.foreground,
                fontsize=8,
            )

    for leg in candidate.legs:
        if spots[0] <= leg.strike <= spots[-1]:
            ax.axvline(
                leg.strike,
                color=th.positive if leg.sign > 0 else th.negative,
                linewidth=0.9,
                alpha=0.45,
            )

    # NOTE: dollar signs must be escaped in matplotlib text. A pair of unescaped "$" is parsed
    # as mathtext, which silently renders "max profit $12,164 - max loss $6,765" as italic
    # gibberish instead of raising.
    max_loss = "unbounded" if candidate.max_loss is None else rf"\${candidate.max_loss:,.0f}"
    max_profit = "unbounded" if candidate.max_profit is None else rf"\${candidate.max_profit:,.0f}"
    ax.set_title(
        f"{result.underlying} — {candidate.name}\n"
        f"max profit {max_profit} · max loss {max_loss} · "
        f"alignment {candidate.alignment:.0%} · per 1 structure",
        fontsize=12,
        loc="left",
    )
    ax.set_xlabel(f"{result.underlying} at {min(leg.expiry for leg in candidate.legs):%Y-%m-%d}")
    ax.set_ylabel(r"P&L per structure (\$)")
    legend = ax.legend(loc="best", framealpha=0.2, fontsize=8)
    for text in legend.get_texts():
        text.set_color(th.foreground)
    th.apply(fig, ax)

    safe = candidate.archetype
    name = filename or f"{result.underlying}_payoff_{safe}.png"
    return _save(fig, Path(out_dir) / name, dpi, th)


def render_all(
    result: AnalysisResult,
    *,
    out_dir: Path = Path("output"),
    theme: str = "dark",
    dpi: int = 140,
    metrics: Sequence[str] = ("gex", "vex", "chex"),
) -> Dict[str, Path]:
    """Render the standard chart set for one analysis. Returns ``{name: path}``."""
    out: Dict[str, Path] = {}
    stamp_dir = Path(out_dir)
    for metric in metrics:
        out[f"{metric}_profile"] = plot_exposure_profile(
            result, metric, out_dir=stamp_dir, theme=theme, dpi=dpi
        )
    out["gex_heatmap"] = plot_exposure_heatmap(
        result, "gex", out_dir=stamp_dir, theme=theme, dpi=dpi
    )
    charm = plot_charm_decay(result, out_dir=stamp_dir, theme=theme, dpi=dpi)
    if charm:
        out["charm_decay"] = charm
    vanna = plot_vanna_scenarios(result, out_dir=stamp_dir, theme=theme, dpi=dpi)
    if vanna:
        out["vanna_scenarios"] = vanna
    term = plot_term_structure(result, out_dir=stamp_dir, theme=theme, dpi=dpi)
    if term:
        out["term_structure"] = term
    return out
