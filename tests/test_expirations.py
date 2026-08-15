"""Expiration calendar and market calendar.

Dates here are checked against **published exchange calendars**, not against the code's own
output. A calendar that is self-consistently wrong is the easiest way for every downstream
cycle read to be quietly off by two days.
"""

from __future__ import annotations

import datetime as dt

import pytest

from dealerflow.expirations import (
    cycle_context,
    expiration_calendar,
    is_quarterly,
    next_spx_monthly,
    next_vix_expiry,
    spx_monthly_expiry,
    third_friday,
    vix_expiry,
)
from dealerflow.marketcal import (
    early_close_days,
    good_friday,
    is_market_open,
    is_trading_day,
    market_holidays,
    next_trading_day,
    previous_trading_day,
    session_bounds,
    to_eastern,
    trading_days_between,
)


class TestThirdFriday:
    @pytest.mark.parametrize(
        ("year", "month", "expected"),
        [
            (2026, 8, dt.date(2026, 8, 21)),
            (2026, 1, dt.date(2026, 1, 16)),
            (2026, 5, dt.date(2026, 5, 15)),
            (2025, 2, dt.date(2025, 2, 21)),
            (2024, 3, dt.date(2024, 3, 15)),
            (2024, 11, dt.date(2024, 11, 15)),
            (2027, 12, dt.date(2027, 12, 17)),
        ],
    )
    def test_known_third_fridays(self, year, month, expected) -> None:
        assert third_friday(year, month) == expected

    def test_always_a_friday_between_the_15th_and_21st(self) -> None:
        for year in range(2020, 2031):
            for month in range(1, 13):
                day = third_friday(year, month)
                assert day.weekday() == 4
                assert 15 <= day.day <= 21


class TestVixExpiry:
    @pytest.mark.parametrize(
        ("year", "month", "expected"),
        [
            # The month the user asked about: VIX expires Wed Aug 19, SPX OpEx Fri Aug 21.
            (2026, 8, dt.date(2026, 8, 19)),
            (2026, 9, dt.date(2026, 9, 16)),
            (2026, 10, dt.date(2026, 10, 21)),
            (2025, 1, dt.date(2025, 1, 22)),
            (2025, 6, dt.date(2025, 6, 18)),
            (2025, 12, dt.date(2025, 12, 17)),
            (2024, 2, dt.date(2024, 2, 14)),
            (2024, 12, dt.date(2024, 12, 18)),
        ],
    )
    def test_known_vix_expirations(self, year, month, expected) -> None:
        assert vix_expiry(year, month) == expected

    def test_vix_expiry_is_thirty_days_before_the_following_spx_expiry(self) -> None:
        """The defining relationship: VIX measures 30-day forward vol."""
        for year in (2025, 2026, 2027):
            for month in range(1, 13):
                vix = vix_expiry(year, month)
                ny, nm = (year + 1, 1) if month == 12 else (year, month + 1)
                spx = spx_monthly_expiry(ny, nm)
                gap = (spx - vix).days
                # Exactly 30 unless a holiday adjustment moved one of the two dates.
                assert 28 <= gap <= 32, f"{year}-{month}: gap {gap}"

    def test_vix_expiry_is_always_a_business_day(self) -> None:
        for year in range(2022, 2031):
            for month in range(1, 13):
                assert is_trading_day(vix_expiry(year, month))

    def test_vix_expiry_is_usually_wednesday(self) -> None:
        """Wednesday unless a holiday forced an adjustment."""
        weekdays = [vix_expiry(2026, m).weekday() for m in range(1, 13)]
        assert weekdays.count(2) >= 10  # at least 10 of 12 land on Wednesday


class TestSpxMonthly:
    def test_good_friday_rolls_expiry_back_to_thursday(self) -> None:
        """April 2025: the third Friday (Apr 18) was Good Friday, so expiry was Thu Apr 17."""
        assert good_friday(2025) == dt.date(2025, 4, 18)
        assert third_friday(2025, 4) == dt.date(2025, 4, 18)
        assert spx_monthly_expiry(2025, 4) == dt.date(2025, 4, 17)

    def test_normal_month_is_the_third_friday(self) -> None:
        assert spx_monthly_expiry(2026, 8) == dt.date(2026, 8, 21)

    def test_expiry_is_always_a_trading_day(self) -> None:
        for year in range(2022, 2031):
            for month in range(1, 13):
                assert is_trading_day(spx_monthly_expiry(year, month))

    def test_quarterly_detection(self) -> None:
        assert is_quarterly(dt.date(2026, 9, 18))
        assert is_quarterly(dt.date(2026, 3, 20))
        assert not is_quarterly(dt.date(2026, 8, 21))
        assert not is_quarterly(dt.date(2026, 9, 17))  # right month, wrong day


class TestCalendarQueries:
    def test_calendar_lists_august_2026_events_in_order(self) -> None:
        events = expiration_calendar(dt.date(2026, 8, 1), dt.date(2026, 8, 31))
        assert [(e.date, e.kind) for e in events] == [
            (dt.date(2026, 8, 19), "vix_monthly"),
            (dt.date(2026, 8, 21), "spx_monthly"),
        ]

    def test_calendar_spans_a_year_boundary(self) -> None:
        events = expiration_calendar(dt.date(2026, 12, 1), dt.date(2027, 1, 31))
        kinds = {e.kind for e in events}
        assert "vix_monthly" in kinds
        assert any(e.kind == "spx_quarterly" for e in events)  # December is quarterly
        assert all(dt.date(2026, 12, 1) <= e.date <= dt.date(2027, 1, 31) for e in events)

    def test_next_vix_expiry_inclusive_and_exclusive(self) -> None:
        on_the_day = dt.date(2026, 8, 19)
        assert next_vix_expiry(on_the_day, inclusive=True).date == on_the_day
        assert next_vix_expiry(on_the_day, inclusive=False).date == dt.date(2026, 9, 16)

    def test_next_spx_monthly(self) -> None:
        assert next_spx_monthly(dt.date(2026, 8, 15)).date == dt.date(2026, 8, 21)
        assert next_spx_monthly(dt.date(2026, 8, 22)).date == dt.date(2026, 9, 18)


class TestCycleContext:
    def test_run_up_to_vix_expiration(self, reference_date) -> None:
        ctx = cycle_context(reference_date)
        assert ctx.next_vix.date == dt.date(2026, 8, 19)
        assert ctx.next_opex.date == dt.date(2026, 8, 21)
        assert ctx.days_to_vix == 4
        assert ctx.days_to_opex == 6
        assert ctx.phase == "pre_vixpiration"
        assert not ctx.in_flow_vacuum

    def test_vixpiration_week(self) -> None:
        ctx = cycle_context(dt.date(2026, 8, 18))
        assert ctx.phase == "vixpiration_week"
        assert ctx.days_to_vix == 1

    def test_post_opex_is_the_flow_vacuum(self) -> None:
        ctx = cycle_context(dt.date(2026, 8, 24))
        assert ctx.phase == "post_opex"
        assert ctx.in_flow_vacuum
        assert ctx.previous_opex.date == dt.date(2026, 8, 21)
        assert ctx.days_since_opex == 3

    def test_mid_cycle(self) -> None:
        ctx = cycle_context(dt.date(2026, 9, 2))
        assert ctx.phase == "mid_cycle"
        assert not ctx.in_flow_vacuum

    def test_narrative_is_non_empty_for_every_phase(self) -> None:
        seen = set()
        for offset in range(0, 60):
            ctx = cycle_context(dt.date(2026, 8, 1) + dt.timedelta(days=offset))
            assert ctx.narrative()
            seen.add(ctx.phase)
        assert {"pre_vixpiration", "vixpiration_week", "opex_window", "post_opex"} <= seen

    def test_summary_is_json_safe(self) -> None:
        import json

        json.dumps(cycle_context(dt.date(2026, 8, 15)).summary())


class TestMarketCalendar:
    def test_known_2026_holidays(self) -> None:
        holidays = market_holidays(2026)
        assert dt.date(2026, 1, 1) in holidays  # New Year's Day
        assert dt.date(2026, 1, 19) in holidays  # MLK
        assert dt.date(2026, 2, 16) in holidays  # Washington's Birthday
        assert dt.date(2026, 4, 3) in holidays  # Good Friday
        assert dt.date(2026, 5, 25) in holidays  # Memorial Day
        assert dt.date(2026, 6, 19) in holidays  # Juneteenth
        # July 4 2026 falls on a Saturday, so the holiday is observed Friday July 3.
        assert dt.date(2026, 7, 3) in holidays
        assert dt.date(2026, 7, 4) not in holidays
        assert dt.date(2026, 9, 7) in holidays  # Labor Day
        assert dt.date(2026, 11, 26) in holidays  # Thanksgiving
        assert dt.date(2026, 12, 25) in holidays  # Christmas

    def test_juneteenth_only_from_2022(self) -> None:
        assert dt.date(2021, 6, 18) not in market_holidays(2021)
        assert dt.date(2022, 6, 20) in market_holidays(2022)  # 19th was a Sunday

    def test_weekend_observance(self) -> None:
        # 2027-01-01 is a Friday: observed on the day itself
        assert dt.date(2027, 1, 1) in market_holidays(2027)
        # 2021-07-04 was a Sunday: observed Monday 2021-07-05
        assert dt.date(2021, 7, 5) in market_holidays(2021)
        assert dt.date(2021, 7, 4) not in market_holidays(2021)

    def test_new_year_falling_on_saturday_does_not_close_the_prior_december(self) -> None:
        """Jan 1 2022 was a Saturday, and the NYSE stayed OPEN on Friday Dec 31 2021.

        The federal weekend-observance rule would roll the holiday back into December, but
        the exchange does not follow it across a year boundary. Pinning this prevents a
        "helpful" future change to the observance logic from inventing a closed session.
        """
        assert dt.date(2021, 12, 31) not in market_holidays(2021)
        assert is_trading_day(dt.date(2021, 12, 31))

    def test_good_friday_dates(self) -> None:
        assert good_friday(2024) == dt.date(2024, 3, 29)
        assert good_friday(2025) == dt.date(2025, 4, 18)
        assert good_friday(2026) == dt.date(2026, 4, 3)

    def test_trading_day_navigation(self) -> None:
        friday = dt.date(2026, 8, 21)
        assert is_trading_day(friday)
        assert not is_trading_day(dt.date(2026, 8, 22))  # Saturday
        assert next_trading_day(friday) == dt.date(2026, 8, 24)
        assert previous_trading_day(dt.date(2026, 8, 24)) == friday
        assert next_trading_day(friday, inclusive=True) == friday

    def test_trading_days_between_skips_weekends_and_holidays(self) -> None:
        # Thu 2026-11-26 is Thanksgiving; Wed 25th -> Mon 30th spans Thu(hol), Fri, Sat, Sun
        assert trading_days_between(dt.date(2026, 11, 25), dt.date(2026, 11, 30)) == 2
        assert trading_days_between(dt.date(2026, 8, 17), dt.date(2026, 8, 21)) == 4
        assert trading_days_between(dt.date(2026, 8, 17), dt.date(2026, 8, 17)) == 0

    def test_session_bounds_and_early_close(self) -> None:
        assert session_bounds(dt.date(2026, 8, 22)) is None  # Saturday
        bounds = session_bounds(dt.date(2026, 8, 21))
        assert bounds is not None
        open_et, close_et = (to_eastern(b) for b in bounds)
        assert (open_et.hour, open_et.minute) == (9, 30)
        assert (close_et.hour, close_et.minute) == (16, 0)

        early = early_close_days(2026)
        assert dt.date(2026, 11, 27) in early  # day after Thanksgiving
        friday_after = session_bounds(dt.date(2026, 11, 27))
        assert friday_after is not None
        assert to_eastern(friday_after[1]).hour == 13

    def test_is_market_open(self) -> None:
        import datetime as dtm

        from dealerflow.marketcal import EASTERN

        during = dtm.datetime(2026, 8, 21, 11, 0, tzinfo=EASTERN)
        before = dtm.datetime(2026, 8, 21, 8, 0, tzinfo=EASTERN)
        weekend = dtm.datetime(2026, 8, 22, 11, 0, tzinfo=EASTERN)
        assert is_market_open(during)
        assert not is_market_open(before)
        assert not is_market_open(weekend)
