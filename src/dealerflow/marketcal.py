"""US equity-market calendar and timezone helpers.

Deliberately dependency-free: no ``pandas_market_calendars``, no ``exchange_calendars``.
Those packages are excellent but heavy, and everything dealerflow needs is a few dozen
lines of rules that are stable for the NYSE/CBOE equity session. Keeping it in-tree means
the calendar is unit-testable against known dates and never breaks on a transitive upgrade.

Covered
-------
* US/Eastern conversion with a pure-Python DST fallback if the tz database is unavailable.
* NYSE/CBOE holidays 1990-2100, including weekend-observance rules and Good Friday.
* Regular session bounds (09:30-16:00 ET) and early closes (13:00 ET) for the
  day-after-Thanksgiving / Christmas Eve / July 3rd pattern.

Not covered
-----------
Unscheduled closures (hurricanes, national days of mourning, 9/11). If you need
tick-accurate historical sessions for those dates, override with a real exchange calendar.
"""

from __future__ import annotations

import datetime as dt
from functools import lru_cache
from typing import Optional, Set, Tuple

__all__ = [
    "EASTERN",
    "early_close_days",
    "easter_sunday",
    "expiry_moment",
    "good_friday",
    "is_holiday",
    "is_market_open",
    "is_trading_day",
    "market_holidays",
    "next_trading_day",
    "now_utc",
    "previous_trading_day",
    "session_bounds",
    "to_eastern",
    "to_utc",
    "trading_days_between",
]

REGULAR_OPEN = dt.time(9, 30)
REGULAR_CLOSE = dt.time(16, 0)
EARLY_CLOSE = dt.time(13, 0)


class _FallbackEastern(dt.tzinfo):
    """US/Eastern implementation used only if the system tz database is missing.

    Implements the post-2007 rule: DST from the second Sunday in March to the first
    Sunday in November. Correct for every date this package cares about (2007+).
    """

    def utcoffset(self, dtime: Optional[dt.datetime]) -> dt.timedelta:
        if dtime is None:
            return dt.timedelta(hours=-5)
        return dt.timedelta(hours=-4) if self._is_dst(dtime) else dt.timedelta(hours=-5)

    def dst(self, dtime: Optional[dt.datetime]) -> dt.timedelta:
        if dtime is None:
            return dt.timedelta(0)
        return dt.timedelta(hours=1) if self._is_dst(dtime) else dt.timedelta(0)

    def tzname(self, dtime: Optional[dt.datetime]) -> str:
        if dtime is None:
            return "EST"
        return "EDT" if self._is_dst(dtime) else "EST"

    @staticmethod
    def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
        first = dt.date(year, month, 1)
        offset = (weekday - first.weekday()) % 7
        return first + dt.timedelta(days=offset + 7 * (n - 1))

    def _is_dst(self, dtime: dt.datetime) -> bool:
        year = dtime.year
        start = dt.datetime.combine(self._nth_weekday(year, 3, 6, 2), dt.time(2, 0))
        end = dt.datetime.combine(self._nth_weekday(year, 11, 6, 1), dt.time(2, 0))
        naive = dtime.replace(tzinfo=None)
        return start <= naive < end


def _load_eastern() -> dt.tzinfo:
    try:
        from zoneinfo import ZoneInfo

        tz = ZoneInfo("America/New_York")
        # Probe: a missing tzdata raises only on lookup, so force one.
        dt.datetime(2026, 7, 1, tzinfo=tz).utcoffset()
        return tz
    except Exception:  # pragma: no cover - exercised only on tzdata-less systems
        return _FallbackEastern()


#: US/Eastern timezone (the market's timezone; all session logic runs here).
EASTERN: dt.tzinfo = _load_eastern()
UTC = dt.timezone.utc


def now_utc() -> dt.datetime:
    """Current time as a timezone-aware UTC datetime."""
    return dt.datetime.now(tz=UTC)


def to_eastern(moment: dt.datetime) -> dt.datetime:
    """Convert an aware datetime to US/Eastern. Naive input is assumed to be UTC."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(EASTERN)


def to_utc(moment: dt.datetime) -> dt.datetime:
    """Convert an aware datetime to UTC. Naive input is assumed to be US/Eastern."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=EASTERN)
    return moment.astimezone(UTC)


# --------------------------------------------------------------------------- holidays
def easter_sunday(year: int) -> dt.date:
    """Gregorian Easter via the anonymous (Meeus/Jones/Butcher) algorithm."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month = (h + ell - 7 * m + 114) // 31
    day = ((h + ell - 7 * m + 114) % 31) + 1
    return dt.date(year, month, day)


def good_friday(year: int) -> dt.date:
    """Good Friday — a US equity-market holiday even though it is not a federal one."""
    return easter_sunday(year) - dt.timedelta(days=2)


def _observed(day: dt.date) -> dt.date:
    """Apply the federal weekend-observance rule (Sat -> Fri, Sun -> Mon)."""
    if day.weekday() == 5:
        return day - dt.timedelta(days=1)
    if day.weekday() == 6:
        return day + dt.timedelta(days=1)
    return day


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    first = dt.date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + dt.timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> dt.date:
    nxt = dt.date(year + 1, 1, 1) if month == 12 else dt.date(year, month + 1, 1)
    last = nxt - dt.timedelta(days=1)
    return last - dt.timedelta(days=(last.weekday() - weekday) % 7)


@lru_cache(maxsize=256)
def market_holidays(year: int) -> Set[dt.date]:
    """Full-day NYSE/CBOE equity holidays for ``year``."""
    days = {
        _observed(dt.date(year, 1, 1)),  # New Year's Day
        _nth_weekday(year, 1, 0, 3),  # MLK Jr. Day (3rd Monday Jan)
        _nth_weekday(year, 2, 0, 3),  # Washington's Birthday (3rd Monday Feb)
        good_friday(year),
        _last_weekday(year, 5, 0),  # Memorial Day (last Monday May)
        _observed(dt.date(year, 7, 4)),  # Independence Day
        _nth_weekday(year, 9, 0, 1),  # Labor Day (1st Monday Sep)
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving (4th Thursday Nov)
        _observed(dt.date(year, 12, 25)),  # Christmas Day
    }
    if year >= 2022:  # Juneteenth became a market holiday in 2022
        days.add(_observed(dt.date(year, 6, 19)))
    return days


@lru_cache(maxsize=256)
def early_close_days(year: int) -> Set[dt.date]:
    """Scheduled 13:00 ET early closes."""
    out: Set[dt.date] = set()
    # Day after Thanksgiving
    out.add(_nth_weekday(year, 11, 3, 4) + dt.timedelta(days=1))
    # Christmas Eve, when it is a weekday and not itself a holiday
    eve = dt.date(year, 12, 24)
    if eve.weekday() < 5 and eve not in market_holidays(year):
        out.add(eve)
    # July 3rd, when it is a weekday and the 4th is the observed holiday
    third = dt.date(year, 7, 3)
    if third.weekday() < 5 and third not in market_holidays(year):
        out.add(third)
    return out


def is_holiday(day: dt.date) -> bool:
    return day in market_holidays(day.year)


def is_trading_day(day: dt.date) -> bool:
    """True if ``day`` is a regular US equity session (not a weekend or holiday)."""
    return day.weekday() < 5 and not is_holiday(day)


def next_trading_day(day: dt.date, *, inclusive: bool = False) -> dt.date:
    cur = day if inclusive else day + dt.timedelta(days=1)
    while not is_trading_day(cur):
        cur += dt.timedelta(days=1)
    return cur


def previous_trading_day(day: dt.date, *, inclusive: bool = False) -> dt.date:
    cur = day if inclusive else day - dt.timedelta(days=1)
    while not is_trading_day(cur):
        cur -= dt.timedelta(days=1)
    return cur


def trading_days_between(start: dt.date, end: dt.date) -> int:
    """Number of trading sessions in ``(start, end]``. Negative if ``end`` precedes ``start``."""
    if end == start:
        return 0
    step = 1 if end > start else -1
    lo, hi = sorted((start, end))
    count = 0
    cur = lo + dt.timedelta(days=1)
    while cur <= hi:
        if is_trading_day(cur):
            count += 1
        cur += dt.timedelta(days=1)
    return count * step


def session_bounds(day: dt.date) -> Optional[Tuple[dt.datetime, dt.datetime]]:
    """UTC (open, close) for ``day``, or ``None`` if the market is closed that day."""
    if not is_trading_day(day):
        return None
    close_time = EARLY_CLOSE if day in early_close_days(day.year) else REGULAR_CLOSE
    open_et = dt.datetime.combine(day, REGULAR_OPEN).replace(tzinfo=EASTERN)
    close_et = dt.datetime.combine(day, close_time).replace(tzinfo=EASTERN)
    return open_et.astimezone(UTC), close_et.astimezone(UTC)


def is_market_open(moment: Optional[dt.datetime] = None) -> bool:
    """True if the US equity regular session is open at ``moment`` (default: now)."""
    moment = moment or now_utc()
    bounds = session_bounds(to_eastern(moment).date())
    if bounds is None:
        return False
    return bounds[0] <= moment <= bounds[1]


def expiry_moment(expiry: dt.date, *, am_settled: bool = False) -> dt.datetime:
    """The UTC instant an option expiring on ``expiry`` stops trading.

    PM-settled (default): 16:00 ET on the expiration date.
    AM-settled (SPX monthlies, VIX): 09:30 ET, since settlement is struck at the open.
    """
    time_et = REGULAR_OPEN if am_settled else REGULAR_CLOSE
    if not am_settled and expiry in early_close_days(expiry.year):
        time_et = EARLY_CLOSE
    return dt.datetime.combine(expiry, time_et).replace(tzinfo=EASTERN).astimezone(UTC)
