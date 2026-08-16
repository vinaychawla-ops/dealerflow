"""Chart series builders: analytics → compact JSON for ECharts.

Separated from the routes so the shape of a chart payload is testable without HTTP, and so the
same series can feed the API, a template, or a future export.

Sizing: an SPX exposure profile is ~524 strikes ≈ 20 KB of JSON, and the full analysis summary
is 6 KB. No pagination or downsampling is needed at this scale; the browser handles it easily
and the whole point of moving to a browser is being able to hover a bar and read the number.

Every series carries its **units** in the payload rather than only in the axis label, because
the units are the thing most easily lost in translation between the analytics and the chart —
GEX is per 1% move, VEX per vol point, CHEX per calendar day.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from ..analysis import AnalysisResult
from ..exposure import EXPOSURE_COLUMNS
from ..strategy import StrategyCandidate, payoff_curve

__all__ = [
    "METRIC_META",
    "charm_series",
    "exposure_series",
    "history_series",
    "level_markers",
    "payoff_series",
    "term_structure_series",
    "vanna_series",
]

#: Display metadata per exposure metric. The unit string is rendered in the tooltip.
METRIC_META: Dict[str, Dict[str, str]] = {
    "gex": {
        "label": "Gamma exposure",
        "unit": "$bn of dealer delta per 1% move in spot",
        "short": "$bn / 1%",
    },
    "vex": {
        "label": "Vanna exposure",
        "unit": "$bn of dealer delta per 1 vol point of IV",
        "short": "$bn / vol pt",
    },
    "chex": {
        "label": "Charm exposure",
        "unit": "$bn of dealer delta per calendar day",
        "short": "$bn / day",
    },
    "dex": {
        "label": "Delta exposure",
        "unit": "$bn of dealer delta",
        "short": "$bn",
    },
}


def level_markers(result: AnalysisResult) -> List[Dict[str, Any]]:
    """Structural levels as chart annotations, skipping any that could not be computed."""
    levels = result.levels
    raw = [
        ("spot", result.spot, "#4da3ff"),
        ("zero gamma", levels.zero_gamma, "#e6e6e6"),
        ("call wall", levels.call_wall, "#3ddc84"),
        ("put wall", levels.put_wall, "#ff5c5c"),
    ]
    return [
        {"name": name, "value": round(float(value), 2), "color": color}
        for name, value, color in raw
        if value is not None and np.isfinite(value)
    ]


def exposure_series(
    result: AnalysisResult,
    metric: str = "gex",
    *,
    strike_window: float = 0.08,
    expiry: Optional[str] = None,
) -> Dict[str, Any]:
    """Signed exposure by strike, split into positive and negative for two-colour bars.

    ECharts colours a bar series uniformly, so the split into ``positive``/``negative`` arrays
    (with ``None`` holes) is what produces green-above / red-below without a per-point style
    function. Holes keep the x-axis aligned across both series.
    """
    metric = metric.lower()
    if metric not in EXPOSURE_COLUMNS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {EXPOSURE_COLUMNS}")

    frame = result.report.contracts
    if expiry:
        frame = frame.loc[frame["expiry"].map(str) == expiry]
        if frame.empty:
            frame = result.report.contracts
    grouped = frame.groupby("strike")[metric].sum().sort_index()

    lo = result.spot * (1 - strike_window)
    hi = result.spot * (1 + strike_window)
    view = grouped.loc[(grouped.index >= lo) & (grouped.index <= hi)]
    if view.empty:
        view = grouped

    strikes = [float(s) for s in view.index]
    values = [float(v) / 1e9 for v in view.to_numpy()]

    meta = METRIC_META[metric]
    return {
        "metric": metric,
        "label": meta["label"],
        "unit": meta["unit"],
        "short_unit": meta["short"],
        "strikes": strikes,
        "positive": [v if v >= 0 else None for v in values],
        "negative": [v if v < 0 else None for v in values],
        "net_bn": round(result.report.totals[metric] / 1e9, 4),
        "levels": level_markers(result),
        "spot": round(result.spot, 2),
    }


def term_structure_series(result: AnalysisResult) -> Dict[str, Any]:
    """ATM implied vol by days-to-expiry, with the VIX level for context."""
    points = result.term.points
    return {
        "dte": [p.dte for p in points],
        "iv_pct": [round(p.atm_iv * 100.0, 4) for p in points],
        "expiries": [p.expiry.isoformat() for p in points],
        "open_interest": [p.open_interest for p in points],
        "vix": result.term.vix_spot,
        "shape": result.term.shape,
        "slope": None if result.term.slope is None else round(result.term.slope, 3),
    }


def charm_series(result: AnalysisResult) -> Dict[str, Any]:
    """Projected daily and cumulative charm flow.

    ``settlement`` is carried separately and is NOT summed into the flow — it is delta leaving
    the book at expiration, a settlement mechanic rather than decay. The chart plots it on its
    own axis so the distinction survives into the UI.
    """
    if result.charm is None or result.charm.frame.empty:
        return {"dates": [], "daily_bn": [], "cumulative_bn": [], "settlement_bn": []}

    frame = result.charm.frame
    return {
        "dates": [str(d) for d in frame["date"]],
        "daily_bn": [round(float(v) / 1e9, 5) for v in frame["daily_flow"]],
        "cumulative_bn": [round(float(v) / 1e9, 5) for v in frame["cumulative_flow"]],
        "settlement_bn": [
            round(float(v) / 1e9, 5) for v in frame.get("settlement_delta_runoff", [])
        ],
        "trading_day": [bool(v) for v in frame["is_trading_day"]],
        "contracts_live": [int(v) for v in frame["contracts_live"]],
        "total_bn": round(result.charm.total_flow / 1e9, 4),
        "direction": "buying" if result.charm.total_flow > 0 else "selling",
    }


def vanna_series(result: AnalysisResult) -> Dict[str, Any]:
    """Dealer hedge flow across the IV shock ladder: repriced vs. the linear estimate."""
    if result.vanna is None or result.vanna.frame.empty:
        return {"shifts": [], "flow_bn": [], "linear_bn": []}

    frame = result.vanna.frame
    return {
        "shifts": [float(v) for v in frame["iv_shift_points"]],
        "flow_bn": [round(float(v) / 1e9, 5) for v in frame["hedge_flow"]],
        "linear_bn": [round(float(v) / 1e9, 5) for v in frame["linear_estimate"]],
        "net_vex_bn": round(result.vanna.net_vex / 1e9, 4),
    }


def payoff_series(
    candidate: StrategyCandidate,
    result: AnalysisResult,
    *,
    window: float = 0.10,
    points: int = 241,
) -> Dict[str, Any]:
    """Payoff curve for a candidate structure, with the flow levels as annotations."""
    spots = np.linspace(result.spot * (1 - window), result.spot * (1 + window), points)
    pnl = payoff_curve(
        candidate,
        spots,
        rate=result.report.config.rate,
        div_yield=result.report.config.div_yield,
    )
    return {
        "name": candidate.name,
        "archetype": candidate.archetype,
        "spots": [round(float(s), 2) for s in spots],
        "pnl": [round(float(v), 2) for v in pnl],
        "breakevens": [round(float(b), 2) for b in candidate.breakevens],
        "strikes": [
            {"strike": leg.strike, "long": leg.sign > 0, "type": leg.opt_type}
            for leg in candidate.legs
        ],
        "levels": level_markers(result),
        "max_profit": candidate.max_profit,
        "max_loss": candidate.max_loss,
        "unbounded_loss": candidate.unbounded_loss,
        "evaluated_at": min(leg.expiry for leg in candidate.legs).isoformat(),
    }


def history_series(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Stored metric history reshaped into parallel arrays for a time-series chart."""

    def column(name: str, scale: float = 1.0) -> List[Optional[float]]:
        out: List[Optional[float]] = []
        for row in records:
            value = row.get(name)
            out.append(None if value is None else round(float(value) * scale, 5))
        return out

    return {
        "as_of": [row.get("as_of") for row in records],
        "spot": column("spot"),
        "zero_gamma": column("zero_gamma"),
        "call_wall": column("call_wall"),
        "put_wall": column("put_wall"),
        "net_gex_bn": column("net_gex", 1e-9),
        "net_vex_bn": column("net_vex", 1e-9),
        "regime": [row.get("regime") for row in records],
    }
