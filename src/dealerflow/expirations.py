"""Expiration cycle calendar: VIX expirations, SPX monthlies, quarterlies.

Dealer flow is not uniform through the month. It builds as open interest concentrates into
an expiration and then *stops* when that open interest settles and vanishes from the book.
Knowing exactly where you are in the cycle is therefore not calendar trivia — it is the
denominator for every flow reading.

Everything here is **computed from the exchange rules**, not hardcoded, and unit-tested
against known published dates.

The rules implemented
---------------------
SPX / index monthly ("OpEx", AM-settled)
    Third Friday of the month. If that Friday is an exchange holiday (e.g. Good Friday),
    expiration moves to the preceding business day.

VIX monthly ("Vixpiration", Wednesday)
    30 days **before** the third Friday of the *following* month — because VIX measures
    30-day forward implied volatility, so the VIX contract expiring today prices the SPX
    options expiring 30 days from today. Per CBOE rules: if that SPX third Friday is a
    holiday, count 30 days back from the preceding business day; if the resulting VIX date
    is itself not a business day, move to the preceding business day.

Quarterly
    The March/June/September/December monthly expiration. Larger than a regular monthly
    because index futures, quarterly options, and many structured products roll together.

Why the VIX date matters to *equity* flow
-----------------------------------------
VIX expiration settles against a Special Opening Quotation of SPX options struck 30 days
out. That forces real activity in the SPX book on the settlement morning, and the VIX
options/futures complex unwinding around it removes a chunk of vega demand from the
market. In practice the window from a few days before Vixpiration through the following
SPX monthly is where supportive vanna/charm flow peaks and then rolls off.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Literal, Optional

from .marketcal import is_trading_day, previous_trading_day

__all__ = [
    "CycleContext",
    "ExpirationEvent",
    "ExpirationKind",
    "cycle_context",
    "expiration_calendar",
    "is_quarterly",
    "next_spx_monthly",
    "next_vix_expiry",
    "spx_monthly_expiry",
    "third_friday",
    "vix_expiry",
]

ExpirationKind = Literal["vix_monthly", "spx_monthly", "spx_quarterly"]

_QUARTER_MONTHS = {3, 6, 9, 12}


@dataclass(frozen=True)
class ExpirationEvent:
    """A single dated expiration event."""

    date: dt.date
    kind: ExpirationKind
    label: str
    am_settled: bool

    def days_from(self, reference: dt.date) -> int:
        """Calendar days from ``reference`` to this event (negative once past)."""
        return (self.date - reference).days

    def summary(self, reference: Optional[dt.date] = None) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "date": self.date.isoformat(),
            "weekday": self.date.strftime("%A"),
            "kind": self.kind,
            "label": self.label,
            "am_settled": self.am_settled,
        }
        if reference is not None:
            out["calendar_days_away"] = self.days_from(reference)
        return out


def third_friday(year: int, month: int) -> dt.date:
    """Third Friday of ``year``-``month``, with no holiday adjustment."""
    first = dt.date(year, month, 1)
    offset = (4 - first.weekday()) % 7  # 4 == Friday
    return first + dt.timedelta(days=offset + 14)


def spx_monthly_expiry(year: int, month: int) -> dt.date:
    """AM-settled SPX monthly expiration: third Friday, rolled back if it is a holiday."""
    friday = third_friday(year, month)
    if not is_trading_day(friday):
        return previous_trading_day(friday)
    return friday


def _add_month(year: int, month: int) -> tuple[int, int]:
    return (year + 1, 1) if month == 12 else (year, month + 1)


def vix_expiry(year: int, month: int) -> dt.date:
    """Standard monthly VIX expiration for ``year``-``month``.

    Computed as 30 days before the following month's SPX third-Friday expiration, with the
    CBOE holiday adjustments applied in the documented order.
    """
    ny, nm = _add_month(year, month)
    target_friday = third_friday(ny, nm)
    if not is_trading_day(target_friday):
        target_friday = previous_trading_day(target_friday)
    candidate = target_friday - dt.timedelta(days=30)
    if not is_trading_day(candidate):
        candidate = previous_trading_day(candidate)
    return candidate


def is_quarterly(day: dt.date) -> bool:
    """True if ``day`` is a March/June/September/December SPX monthly expiration."""
    return day.month in _QUARTER_MONTHS and day == spx_monthly_expiry(day.year, day.month)


def _events_for_month(year: int, month: int) -> List[ExpirationEvent]:
    vix = vix_expiry(year, month)
    spx = spx_monthly_expiry(year, month)
    quarterly = month in _QUARTER_MONTHS
    return [
        ExpirationEvent(
            date=vix,
            kind="vix_monthly",
            label=f"VIX expiration ({vix.strftime('%b %Y')})",
            am_settled=True,
        ),
        ExpirationEvent(
            date=spx,
            kind="spx_quarterly" if quarterly else "spx_monthly",
            label=(
                f"SPX quarterly OpEx ({spx.strftime('%b %Y')})"
                if quarterly
                else f"SPX monthly OpEx ({spx.strftime('%b %Y')})"
            ),
            am_settled=True,
        ),
    ]


def _iter_months(start: dt.date, end: dt.date) -> Iterator[tuple[int, int]]:
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        yield year, month
        year, month = _add_month(year, month)


def expiration_calendar(start: dt.date, end: dt.date) -> List[ExpirationEvent]:
    """All monthly VIX and SPX expiration events with dates in ``[start, end]``."""
    events: List[ExpirationEvent] = []
    # Widen by a month on each side so events near the boundary are not missed.
    scan_start = start - dt.timedelta(days=45)
    scan_end = end + dt.timedelta(days=45)
    for year, month in _iter_months(scan_start, scan_end):
        events.extend(e for e in _events_for_month(year, month) if start <= e.date <= end)
    return sorted(events, key=lambda e: (e.date, e.kind))


def next_vix_expiry(reference: dt.date, *, inclusive: bool = True) -> ExpirationEvent:
    """The next standard VIX expiration on or after ``reference``."""
    year, month = reference.year, reference.month
    for _ in range(4):
        candidate = vix_expiry(year, month)
        if candidate > reference or (inclusive and candidate == reference):
            return ExpirationEvent(
                date=candidate,
                kind="vix_monthly",
                label=f"VIX expiration ({candidate.strftime('%b %Y')})",
                am_settled=True,
            )
        year, month = _add_month(year, month)
    raise RuntimeError("could not locate next VIX expiration")  # pragma: no cover


def next_spx_monthly(reference: dt.date, *, inclusive: bool = True) -> ExpirationEvent:
    """The next SPX monthly (or quarterly) OpEx on or after ``reference``."""
    year, month = reference.year, reference.month
    for _ in range(4):
        candidate = spx_monthly_expiry(year, month)
        if candidate > reference or (inclusive and candidate == reference):
            quarterly = month in _QUARTER_MONTHS
            return ExpirationEvent(
                date=candidate,
                kind="spx_quarterly" if quarterly else "spx_monthly",
                label=(
                    f"SPX quarterly OpEx ({candidate.strftime('%b %Y')})"
                    if quarterly
                    else f"SPX monthly OpEx ({candidate.strftime('%b %Y')})"
                ),
                am_settled=True,
            )
        year, month = _add_month(year, month)
    raise RuntimeError("could not locate next SPX monthly")  # pragma: no cover


@dataclass(frozen=True)
class CycleContext:
    """Where a given date sits in the monthly expiration cycle.

    Attributes
    ----------
    phase:
        ``pre_vixpiration``  — inside the run-up to VIX expiration (flows building)
        ``vixpiration_week`` — VIX expiration is this week or today
        ``opex_window``      — between VIX expiration and SPX monthly OpEx
        ``post_opex``        — the first sessions after OpEx, when expiring open interest
                               has settled and supportive flow has rolled off ("flow vacuum")
        ``mid_cycle``        — no monthly expiration nearby
    """

    reference: dt.date
    next_vix: ExpirationEvent
    next_opex: ExpirationEvent
    previous_opex: ExpirationEvent
    days_to_vix: int
    days_to_opex: int
    days_since_opex: int
    phase: str

    @property
    def in_flow_vacuum(self) -> bool:
        """True in the post-OpEx window where supportive vanna/charm flow has rolled off."""
        return self.phase == "post_opex"

    def summary(self) -> Dict[str, Any]:
        return {
            "reference": self.reference.isoformat(),
            "phase": self.phase,
            "in_flow_vacuum": self.in_flow_vacuum,
            "next_vix_expiration": self.next_vix.summary(self.reference),
            "next_spx_opex": self.next_opex.summary(self.reference),
            "previous_spx_opex": self.previous_opex.summary(self.reference),
            "days_to_vix_expiration": self.days_to_vix,
            "days_to_opex": self.days_to_opex,
            "days_since_opex": self.days_since_opex,
        }

    def narrative(self) -> str:
        """One-paragraph plain-English read of the cycle position."""
        bits = {
            "pre_vixpiration": (
                f"{self.days_to_vix} calendar days before {self.next_vix.date:%b %d} VIX expiration, "
                f"{self.days_to_opex} before {self.next_opex.date:%b %d} SPX OpEx. Open interest is still "
                "concentrated in the expiring cycle, so charm and vanna flow is building rather than fading."
            ),
            "vixpiration_week": (
                f"VIX expiration is {'today' if self.days_to_vix == 0 else f'in {self.days_to_vix} day(s)'} "
                f"({self.next_vix.date:%b %d}). Settlement runs off a Special Opening Quotation of SPX options, "
                "so expect concentrated, occasionally two-way activity in the SPX book that morning, with "
                f"SPX OpEx following on {self.next_opex.date:%b %d}."
            ),
            "opex_window": (
                f"Between VIX expiration and SPX OpEx on {self.next_opex.date:%b %d} ({self.days_to_opex} days). "
                "This is typically where charm flow peaks: front-cycle deltas are decaying fastest and the "
                "expiring open interest is still on the book."
            ),
            "post_opex": (
                f"{self.days_since_opex} session-days past {self.previous_opex.date:%b %d} OpEx. The expiring "
                "open interest has settled and left the book, so the mechanical bid it was generating is gone. "
                "This is the flow-vacuum window where realised volatility tends to pick up and where a market "
                "that had been grinding higher on flow alone becomes vulnerable."
            ),
            "mid_cycle": (
                f"Mid-cycle: {self.days_to_vix} days to VIX expiration, {self.days_to_opex} to SPX OpEx. "
                "Monthly-cycle flow is not the dominant force here; weekly and 0DTE positioning matters more."
            ),
        }
        return bits.get(self.phase, "")


def cycle_context(reference: dt.date, *, vacuum_days: int = 5) -> CycleContext:
    """Classify ``reference``'s position in the expiration cycle.

    Parameters
    ----------
    vacuum_days:
        How many calendar days after OpEx still count as the post-OpEx flow vacuum.
    """
    nvix = next_vix_expiry(reference)
    nopex = next_spx_monthly(reference)

    # Previous OpEx: walk back a month at a time until we find one at/before reference.
    year, month = reference.year, reference.month
    prev: Optional[dt.date] = None
    for _ in range(4):
        candidate = spx_monthly_expiry(year, month)
        if candidate < reference:
            prev = candidate
            break
        month -= 1
        if month == 0:
            year, month = year - 1, 12
    if prev is None:  # pragma: no cover - only if reference precedes the first OpEx scanned
        prev = spx_monthly_expiry(year, month)
    previous_opex = ExpirationEvent(
        date=prev,
        kind="spx_quarterly" if is_quarterly(prev) else "spx_monthly",
        label=f"SPX OpEx ({prev.strftime('%b %Y')})",
        am_settled=True,
    )

    days_to_vix = (nvix.date - reference).days
    days_to_opex = (nopex.date - reference).days
    days_since_opex = (reference - prev).days

    if days_since_opex <= vacuum_days:
        phase = "post_opex"
    elif days_to_vix <= 0 or days_to_vix <= 3:
        phase = "vixpiration_week"
    elif days_to_vix < days_to_opex and days_to_vix <= 10:
        phase = "pre_vixpiration"
    elif days_to_opex <= 7:
        phase = "opex_window"
    else:
        phase = "mid_cycle"

    return CycleContext(
        reference=reference,
        next_vix=nvix,
        next_opex=nopex,
        previous_opex=previous_opex,
        days_to_vix=days_to_vix,
        days_to_opex=days_to_opex,
        days_since_opex=days_since_opex,
        phase=phase,
    )
