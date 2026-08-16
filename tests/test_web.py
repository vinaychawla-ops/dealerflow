"""Web application tests.

Fully offline: the store is seeded from the committed SPY fixture, so no test touches a
provider. The background snapshot poller is disabled so no task outlives a test.

The tests that matter most are the **security** ones and the **disclosure** ones. A chart that
renders slightly wrong is a cosmetic bug; an unauthenticated endpoint on a VPS, or a strategy
page that shows the headline numbers without the risks, is a real one.
"""

from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("fastapi", reason="web extra not installed")

from fastapi.testclient import TestClient

from dealerflow.config import Settings
from dealerflow.store import SnapshotStore
from dealerflow.web.app import build_app
from dealerflow.web.security import (
    LoginThrottle,
    RateLimiter,
    csrf_matches,
    hash_password,
    verify_password,
)
from dealerflow.web.services import MarketOverrides

PASSWORD = "correct-horse-battery-staple"


def run_async(coro):
    """Run a coroutine and leave the thread with a usable event loop afterwards.

    ``asyncio.run`` closes its loop and clears the thread's current loop, which on Python 3.9
    makes the *next* ``TestClient`` fixture fail with "There is no current event loop". Setting
    a fresh loop afterwards keeps the sync and async tests from interfering.
    """
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()
        asyncio.set_event_loop(asyncio.new_event_loop())


@pytest.fixture
def seeded_settings(tmp_path, spy_snapshot) -> Settings:
    """Settings pointed at a temp store already containing one SPY snapshot."""
    settings = Settings(
        watchlist=["SPY"],
        providers=["cboe"],
        store_path=tmp_path / "web.db",
        parquet_dir=None,
        alerts_file=None,
        notifiers=[],
        market={"max_dte": None, "strike_window": None},
        output={"directory": tmp_path / "out"},
    )
    store = SnapshotStore(settings.store_path)
    snapshot_id = store.save_snapshot(spy_snapshot)
    from dealerflow.analysis import analyze_snapshot

    store.save_metrics(snapshot_id, analyze_snapshot(spy_snapshot, settings).metrics())
    return settings


@pytest.fixture
def open_client(seeded_settings) -> TestClient:
    """Client for an app with no password — the local-use posture."""
    app = build_app(seeded_settings, host="127.0.0.1", enable_poller=False)
    with TestClient(app) as client:
        yield client


@pytest.fixture
def secure_settings(seeded_settings) -> Settings:
    seeded_settings.web.password_hash = hash_password(PASSWORD)
    seeded_settings.web.secret_key = "unit-test-secret-key-not-for-production-use"
    return seeded_settings


@pytest.fixture
def secure_client(secure_settings) -> TestClient:
    app = build_app(secure_settings, host="127.0.0.1", enable_poller=False)
    with TestClient(app) as client:
        yield client


def _csrf(client: TestClient, path: str = "/login") -> str:
    """Pull the CSRF token out of a rendered form."""
    body = client.get(path).text
    marker = 'name="csrf_token" value="'
    if marker in body:
        return body.split(marker, 1)[1].split('"', 1)[0]
    marker = 'hx-headers=\'{"X-CSRF-Token": "'
    return body.split(marker, 1)[1].split('"', 1)[0]


def _login(client: TestClient) -> None:
    token = _csrf(client)
    response = client.post(
        "/login",
        data={"password": PASSWORD, "csrf_token": token, "next": "/"},
        follow_redirects=False,
    )
    assert response.status_code == 303, response.text


# --------------------------------------------------------------------------- security
class TestAuthentication:
    def test_open_mode_requires_loopback(self, seeded_settings) -> None:
        """Refusing to bind publicly without a password is the guardrail that matters.

        Without it, the most likely deployment mistake — copying the local command onto a VPS
        — silently publishes the whole app.
        """
        from dealerflow.errors import DealerflowError

        with pytest.raises(DealerflowError, match="refusing to serve"):
            build_app(seeded_settings, host="0.0.0.0", enable_poller=False)

    def test_open_mode_allows_loopback(self, open_client) -> None:
        assert open_client.get("/").status_code == 200

    def test_pages_redirect_when_unauthenticated(self, secure_client) -> None:
        response = secure_client.get("/", follow_redirects=False)
        assert response.status_code == 303
        assert "/login" in response.headers["location"]

    def test_api_returns_401_when_unauthenticated(self, secure_client) -> None:
        """API callers get a status code, not an HTML login page rendered into a chart."""
        assert secure_client.get("/api/analysis/SPY").status_code == 401

    def test_healthz_is_public_and_reveals_nothing(self, secure_client) -> None:
        response = secure_client.get("/healthz")
        assert response.status_code == 200
        payload = response.json()
        assert payload["status"] == "ok"
        assert set(payload) == {"status", "version"}  # no symbols, no store contents

    def test_login_success_then_access(self, secure_client) -> None:
        _login(secure_client)
        assert secure_client.get("/").status_code == 200
        assert secure_client.get("/api/analysis/SPY").status_code == 200

    def test_login_rejects_wrong_password(self, secure_client) -> None:
        token = _csrf(secure_client)
        response = secure_client.post(
            "/login", data={"password": "wrong", "csrf_token": token, "next": "/"}
        )
        assert response.status_code == 401
        assert secure_client.get("/", follow_redirects=False).status_code == 303

    def test_logout_clears_the_session(self, secure_client) -> None:
        _login(secure_client)
        token = _csrf(secure_client, "/")
        secure_client.post("/logout", data={"csrf_token": token}, follow_redirects=False)
        assert secure_client.get("/", follow_redirects=False).status_code == 303

    def test_login_redirect_target_must_be_local(self, secure_client) -> None:
        """An open-redirect would let a phishing link bounce through this app."""
        token = _csrf(secure_client)
        response = secure_client.post(
            "/login",
            data={"password": PASSWORD, "csrf_token": token, "next": "https://evil.example/"},
            follow_redirects=False,
        )
        assert response.headers["location"] == "/"


class TestCSRF:
    def test_post_without_token_is_rejected(self, open_client) -> None:
        assert open_client.post("/actions/refresh/SPY").status_code == 403

    def test_post_with_wrong_token_is_rejected(self, open_client) -> None:
        open_client.get("/")  # mint a session token
        response = open_client.post(
            "/actions/overrides",
            data={"risk_free_rate": "0.05", "csrf_token": "not-the-token"},
        )
        assert response.status_code == 403

    def test_post_with_valid_token_succeeds(self, open_client) -> None:
        token = _csrf(open_client, "/")
        response = open_client.post(
            "/actions/overrides",
            data={"dealer_convention": "inverted", "csrf_token": token},
        )
        assert response.status_code == 200

    def test_header_token_is_accepted(self, open_client) -> None:
        """HTMX sends the token as a header rather than a form field."""
        token = _csrf(open_client, "/")
        response = open_client.post("/actions/cache/clear", headers={"X-CSRF-Token": token})
        assert response.status_code == 200


class TestSecurityHeaders:
    def test_csp_forbids_remote_scripts(self, open_client) -> None:
        """Vendoring the JS locally is only worth it if the CSP actually forbids CDNs."""
        csp = open_client.get("/").headers["content-security-policy"]
        assert "script-src 'self'" in csp
        assert "frame-ancestors 'none'" in csp
        assert "cdn" not in csp and "unpkg" not in csp

    def test_standard_headers_present(self, open_client) -> None:
        headers = open_client.get("/").headers
        assert headers["x-content-type-options"] == "nosniff"
        assert headers["x-frame-options"] == "DENY"
        assert "referrer-policy" in headers

    def test_api_docs_disabled_by_default(self, open_client) -> None:
        assert open_client.get("/api/docs").status_code == 404


class TestRateLimiting:
    def test_refresh_is_limited(self, open_client, monkeypatch) -> None:
        """The limit protects the upstream provider from this server, not the reverse."""

        async def fake_refresh(symbol: str):
            return False, "stubbed"

        monkeypatch.setattr(open_client.app.state.service, "refresh", fake_refresh)
        token = _csrf(open_client, "/")
        limit = open_client.app.state.settings.web.refresh_max_per_window

        for _ in range(limit):
            ok = open_client.post("/actions/refresh/SPY", headers={"X-CSRF-Token": token})
            assert ok.status_code == 200

        blocked = open_client.post("/actions/refresh/SPY", headers={"X-CSRF-Token": token})
        assert blocked.status_code == 429
        assert "rate limited" in blocked.text

    def test_json_refresh_sets_retry_after(self, open_client, monkeypatch) -> None:
        async def fake_refresh(symbol: str):
            return False, "stubbed"

        monkeypatch.setattr(open_client.app.state.service, "refresh", fake_refresh)
        token = _csrf(open_client, "/")
        for _ in range(open_client.app.state.settings.web.refresh_max_per_window):
            open_client.post("/actions/api/refresh/SPY", headers={"X-CSRF-Token": token})
        blocked = open_client.post("/actions/api/refresh/SPY", headers={"X-CSRF-Token": token})
        assert blocked.status_code == 429
        assert "Retry-After" in blocked.headers


# --------------------------------------------------------------------------- pages
class TestPages:
    @pytest.mark.parametrize(
        "path",
        ["/", "/symbol/SPY", "/strategy/SPY", "/history/SPY", "/calendar", "/settings"],
    )
    def test_pages_render(self, open_client, path) -> None:
        response = open_client.get(path)
        assert response.status_code == 200, response.text[:400]
        assert "<!DOCTYPE html>" in response.text

    def test_symbol_page_shows_row_accounting(self, open_client) -> None:
        """The data-quality disclosure must survive the port from CLI to browser."""
        body = open_client.get("/symbol/SPY").text
        assert "rows:" in body
        assert "no IV" in body

    def test_overview_shows_the_convention_assumption(self, open_client) -> None:
        body = open_client.get("/").text
        assert "long calls and short puts" in body
        assert "Not investment advice" in body

    def test_missing_symbol_gets_a_helpful_page_not_a_crash(self, open_client) -> None:
        response = open_client.get("/symbol/NVDA")
        assert response.status_code == 200
        assert "No stored snapshot" in response.text

    def test_calendar_works_with_an_empty_store(self, tmp_path) -> None:
        settings = Settings(
            watchlist=["SPY"],
            store_path=tmp_path / "empty.db",
            parquet_dir=None,
            alerts_file=None,
            notifiers=[],
        )
        app = build_app(settings, host="127.0.0.1", enable_poller=False)
        with TestClient(app) as client:
            response = client.get("/calendar")
            assert response.status_code == 200
            assert "VIX expiration" in response.text

    def test_unknown_page_is_a_clean_404(self, open_client) -> None:
        response = open_client.get("/nope")
        assert response.status_code == 404
        assert "Traceback" not in response.text


class TestStrategyDisclosure:
    """The port to a web UI must not lose the caveats. This is a real regression risk."""

    def test_strategy_page_shows_risks_and_invalidation(self, open_client) -> None:
        body = open_client.get("/strategy/SPY?dte=2&min_oi=0&min_dte=1").text
        assert "not investment advice" in body.lower()
        if "No candidate structures" not in body:
            assert "Thesis is void if" in body
            assert "Risks" in body
            assert "capital at risk" in body

    def test_strategy_api_always_carries_the_disclaimer(self, open_client) -> None:
        payload = open_client.get("/api/strategies/SPY?dte=2&min_oi=0&min_dte=1").json()
        assert "disclaimer" in payload
        assert "not investment advice" in payload["disclaimer"].lower()
        for candidate in payload["candidates"]:
            assert candidate["risks"], "a candidate without risks is a defect"
            assert candidate["invalidation"]
            assert "capital_at_risk" in candidate

    def test_no_position_sizing_anywhere_in_the_ui(self, open_client) -> None:
        body = open_client.get("/strategy/SPY?dte=2&min_oi=0&min_dte=1").text.lower()
        for forbidden in ("recommended size", "% of your account", "kelly", "contracts to trade"):
            assert forbidden not in body


# --------------------------------------------------------------------------- API
class TestApi:
    def test_analysis_matches_the_library(self, open_client, spy_snapshot, seeded_settings) -> None:
        """The API must not diverge from what the CLI and library produce."""
        from dealerflow.analysis import analyze_snapshot

        expected = analyze_snapshot(spy_snapshot, seeded_settings)
        payload = open_client.get("/api/analysis/SPY").json()
        assert payload["exposures"]["totals"]["gex"] == pytest.approx(
            expected.report.totals["gex"], rel=1e-9
        )

    def test_exposure_series_shape(self, open_client) -> None:
        payload = open_client.get("/api/series/exposure/SPY?metric=gex").json()
        assert len(payload["strikes"]) == len(payload["positive"]) == len(payload["negative"])
        assert payload["unit"] == "$bn of dealer delta per 1% move in spot"
        # The split is what produces two-colour bars; a value belongs to exactly one series.
        for pos, neg in zip(payload["positive"], payload["negative"]):
            assert pos is None or neg is None

    def test_every_metric_carries_its_unit(self, open_client) -> None:
        """Units are the thing most easily lost between analytics and chart."""
        units = set()
        for metric in ("gex", "vex", "chex", "dex"):
            payload = open_client.get(f"/api/series/exposure/SPY?metric={metric}").json()
            assert payload["unit"]
            units.add(payload["unit"])
        assert len(units) == 4, "each metric must have a distinct unit string"

    def test_unknown_metric_rejected(self, open_client) -> None:
        assert open_client.get("/api/series/exposure/SPY?metric=vomma").status_code == 400

    def test_out_of_range_window_rejected(self, open_client) -> None:
        assert open_client.get("/api/series/exposure/SPY?window=99").status_code == 422

    def test_missing_symbol_is_404_with_guidance(self, open_client) -> None:
        response = open_client.get("/api/analysis/NVDA")
        assert response.status_code == 404
        assert "refresh" in response.json()["detail"].lower()

    def test_charm_series_separates_settlement_runoff(self, open_client) -> None:
        """Settlement runoff must stay a separate series, never folded into the flow."""
        payload = open_client.get("/api/series/charm/SPY?days=6").json()
        assert "settlement_bn" in payload
        assert "daily_bn" in payload
        assert len(payload["dates"]) == len(payload["daily_bn"])

    def test_vanna_series_includes_both_estimates(self, open_client) -> None:
        payload = open_client.get("/api/series/vanna/SPY").json()
        assert len(payload["shifts"]) == len(payload["flow_bn"]) == len(payload["linear_bn"])

    def test_payoff_series(self, open_client) -> None:
        candidates = open_client.get("/api/strategies/SPY?dte=2&min_oi=0&min_dte=1").json()[
            "candidates"
        ]
        if not candidates:
            pytest.skip("fixture produced no candidates")
        archetype = candidates[0]["archetype"]
        payload = open_client.get(
            f"/api/series/payoff/SPY/{archetype}?dte=2&min_oi=0&min_dte=1"
        ).json()
        assert len(payload["spots"]) == len(payload["pnl"])
        assert "unbounded_loss" in payload

    def test_payoff_unknown_archetype_is_404(self, open_client) -> None:
        assert open_client.get("/api/series/payoff/SPY/unicorn?dte=2").status_code == 404

    def test_calendar_needs_no_market_data(self, open_client) -> None:
        payload = open_client.get("/api/calendar?start=2026-08-15&months=2").json()
        assert payload["cycle"]["phase"] == "pre_vixpiration"
        assert any(e["date"] == "2026-08-19" for e in payload["events"])

    def test_calendar_rejects_a_bad_date(self, open_client) -> None:
        assert open_client.get("/api/calendar?start=15-08-2026").status_code == 400

    def test_expiries_endpoint(self, open_client) -> None:
        payload = open_client.get("/api/expiries/SPY").json()
        assert payload["expiries"]
        assert {"date", "dte", "label"} <= set(payload["expiries"][0])


# --------------------------------------------------------------------------- overrides
class TestMarketOverrides:
    def test_overrides_are_validated_server_side(self, open_client) -> None:
        """A client-supplied rate changes every number on the page, so it is never trusted."""
        token = _csrf(open_client, "/")
        response = open_client.post(
            "/actions/overrides",
            data={"risk_free_rate": "4.0", "csrf_token": token},  # 400%, not 4%
        )
        assert response.status_code == 400
        assert "sane range" in response.text or "Rejected" in response.text

    def test_invalid_convention_rejected(self, open_client) -> None:
        token = _csrf(open_client, "/")
        response = open_client.post(
            "/actions/overrides",
            data={"dealer_convention": "wishful", "csrf_token": token},
        )
        assert response.status_code == 400

    def test_convention_toggle_changes_the_numbers(self, open_client) -> None:
        """The stress-test button must actually re-run the analysis, not just relabel it."""
        before = open_client.get("/api/analysis/SPY").json()["exposures"]["totals"]["gex"]

        token = _csrf(open_client, "/")
        assert (
            open_client.post(
                "/actions/convention/toggle", headers={"X-CSRF-Token": token}
            ).status_code
            == 200
        )

        after = open_client.get("/api/analysis/SPY").json()["exposures"]["totals"]["gex"]
        assert after == pytest.approx(-before, rel=1e-9)

    def test_overrides_reset(self, open_client) -> None:
        token = _csrf(open_client, "/")
        open_client.post("/actions/convention/toggle", headers={"X-CSRF-Token": token})
        flipped = open_client.get("/api/analysis/SPY").json()["exposures"]["totals"]["gex"]

        open_client.post("/actions/overrides/reset", headers={"X-CSRF-Token": token})
        restored = open_client.get("/api/analysis/SPY").json()["exposures"]["totals"]["gex"]
        assert restored == pytest.approx(-flipped, rel=1e-9)

    def test_active_overrides_are_visible_in_the_ui(self, open_client) -> None:
        """An overridden page must say so; silently different numbers would be a trap."""
        token = _csrf(open_client, "/")
        open_client.post("/actions/convention/toggle", headers={"X-CSRF-Token": token})
        body = open_client.get("/").text
        assert "Session assumptions active" in body

    def test_apply_is_a_pure_function_of_settings(self, seeded_settings) -> None:
        overrides = MarketOverrides(dealer_convention="inverted")
        updated = overrides.apply(seeded_settings)
        assert updated.market.dealer_convention == "inverted"
        assert seeded_settings.market.dealer_convention == "standard"  # original untouched

    def test_empty_overrides_are_a_noop(self, seeded_settings) -> None:
        assert MarketOverrides().apply(seeded_settings) is seeded_settings


# --------------------------------------------------------------------------- caching
class TestServiceCaching:
    """Driven through ``asyncio.run`` rather than an async-test plugin.

    The anyio pytest plugin closes the event loop it creates, which then breaks the next
    ``TestClient`` fixture on Python 3.9 with "no current event loop". Running each coroutine
    in its own loop avoids the interaction entirely and keeps the suite plugin-free.
    """

    def test_cache_returns_identical_results(self, seeded_settings) -> None:
        from dealerflow.web.services import AnalysisService

        async def scenario():
            service = AnalysisService(seeded_settings)
            return await service.get_analysis("SPY"), await service.get_analysis("SPY")

        first, second = run_async(scenario())
        assert first is not None and second is not None
        # Same underlying object: the key (symbol, snapshot_id, config hash) is complete.
        assert first.result is second.result

    def test_overrides_produce_a_different_cache_entry(self, seeded_settings) -> None:
        from dealerflow.web.services import AnalysisService

        async def scenario():
            service = AnalysisService(seeded_settings)
            base = await service.get_analysis("SPY")
            flipped = await service.get_analysis(
                "SPY", MarketOverrides(dealer_convention="inverted")
            )
            return base, flipped

        base, flipped = run_async(scenario())
        assert base is not None and flipped is not None
        assert base.result is not flipped.result
        assert base.result.report.totals["gex"] == pytest.approx(
            -flipped.result.report.totals["gex"], rel=1e-9
        )

    def test_unknown_symbol_returns_none_not_an_error(self, seeded_settings) -> None:
        from dealerflow.web.services import AnalysisService

        async def scenario():
            return await AnalysisService(seeded_settings).get_analysis("NVDA")

        assert run_async(scenario()) is None


# --------------------------------------------------------------------------- primitives
class TestSecurityPrimitives:
    def test_password_round_trip(self) -> None:
        stored = hash_password(PASSWORD)
        assert verify_password(PASSWORD, stored)
        assert not verify_password("wrong", stored)

    def test_hashes_are_salted(self) -> None:
        assert hash_password(PASSWORD) != hash_password(PASSWORD)

    def test_malformed_hash_never_authenticates(self) -> None:
        for stored in ("", "garbage", "scrypt$bad", "md5$1$1$1$aaaa$bbbb"):
            assert not verify_password(PASSWORD, stored)

    def test_empty_password_rejected(self) -> None:
        with pytest.raises(ValueError):
            hash_password("")
        assert not verify_password("", hash_password(PASSWORD))

    def test_csrf_comparison(self) -> None:
        assert csrf_matches("abc", "abc")
        assert not csrf_matches("abc", "abd")
        assert not csrf_matches(None, "abc")
        assert not csrf_matches("abc", None)

    def test_rate_limiter_window(self) -> None:
        limiter = RateLimiter(max_events=2, window_seconds=60.0)
        assert limiter.check("k")[0]
        assert limiter.check("k")[0]
        allowed, retry = limiter.check("k")
        assert not allowed
        assert retry > 0
        assert limiter.check("other")[0]  # keys are independent

    def test_login_throttle_backs_off(self) -> None:
        throttle = LoginThrottle(free_attempts=2, base_delay=1.0)
        assert throttle.record_failure("ip") == 0.0
        assert throttle.record_failure("ip") == 0.0
        assert throttle.record_failure("ip") == 1.0
        assert throttle.record_failure("ip") == 2.0
        assert throttle.blocked_for("ip") > 0
        throttle.record_success("ip")
        assert throttle.blocked_for("ip") == 0.0


class TestSeriesBuilders:
    def test_series_are_json_serialisable(self, open_client) -> None:
        for path in (
            "/api/series/exposure/SPY",
            "/api/series/term/SPY",
            "/api/series/charm/SPY",
            "/api/series/vanna/SPY",
            "/api/series/history/SPY",
        ):
            json.dumps(open_client.get(path).json())

    def test_level_markers_skip_missing_levels(self, spy_snapshot, seeded_settings) -> None:
        from dealerflow.analysis import analyze_snapshot
        from dealerflow.web.series import level_markers

        result = analyze_snapshot(spy_snapshot, seeded_settings)
        markers = level_markers(result)
        assert all(m["value"] is not None for m in markers)
        assert any(m["name"] == "spot" for m in markers)


# --------------------------------------------------------------------------- events
class TestEventBroker:
    """The SSE fan-out. Its important property is that one stalled client cannot wedge others."""

    def test_publish_reaches_every_subscriber(self) -> None:
        from dealerflow.web.events import EventBroker, ServerEvent

        broker = EventBroker()
        a, b = broker.subscribe(), broker.subscribe()
        broker.publish(ServerEvent("snapshot", {"underlying": "SPX"}))

        assert a.get_nowait().data["underlying"] == "SPX"
        assert b.get_nowait().data["underlying"] == "SPX"
        assert broker.subscriber_count == 2

    def test_slow_subscriber_drops_events_instead_of_blocking(self) -> None:
        """A wedged browser tab must never apply backpressure to the publisher."""
        from dealerflow.web.events import EventBroker, ServerEvent

        broker = EventBroker(queue_size=2)
        queue = broker.subscribe()
        for i in range(10):
            broker.publish(ServerEvent("snapshot", {"n": i}))  # must not raise or hang

        assert queue.qsize() == 2  # bounded; the rest were dropped

    def test_unsubscribe(self) -> None:
        from dealerflow.web.events import EventBroker, ServerEvent

        broker = EventBroker()
        queue = broker.subscribe()
        broker.unsubscribe(queue)
        broker.publish(ServerEvent("snapshot", {}))
        assert queue.empty()
        assert broker.subscriber_count == 0

    def test_wire_format_is_valid_sse(self) -> None:
        from dealerflow.web.events import ServerEvent

        frame = ServerEvent("snapshot", {"underlying": "SPX", "snapshot_id": 7}).encode()
        assert frame.startswith("event: snapshot\n")
        assert "data: " in frame
        assert frame.endswith("\n\n")  # a frame is only dispatched on the blank line
        payload = json.loads(frame.split("data: ", 1)[1].strip())
        assert payload["snapshot_id"] == 7

    def test_stream_emits_a_connected_frame_then_events(self) -> None:
        from dealerflow.web.events import EventBroker, ServerEvent

        broker = EventBroker()
        queue = broker.subscribe()

        async def scenario():
            stream = broker.stream(queue)
            first = await stream.__anext__()
            broker.publish(ServerEvent("snapshot", {"underlying": "SPY"}))
            second = await stream.__anext__()
            await stream.aclose()
            return first, second

        first, second = run_async(scenario())
        assert "event: connected" in first
        assert "SPY" in second

    def test_sse_endpoint_sets_no_buffering_headers(self, open_client) -> None:
        """Without X-Accel-Buffering, nginx holds every event until the stream closes.

        The response object is inspected directly rather than through the test client: the
        stream is infinite by design, so consuming it through ``TestClient.stream`` would block
        forever waiting for an end that never comes.
        """
        from dealerflow.web.routes.stream import events

        request = type("Req", (), {"app": type("App", (), {"state": open_client.app.state})()})()
        response = run_async(events(request))

        assert response.media_type == "text/event-stream"
        assert response.headers["x-accel-buffering"] == "no"
        assert "no-cache" in response.headers["cache-control"]


# --------------------------------------------------------------------------- vendoring
class TestAssetVendoring:
    def test_downloads_and_records_hashes(self, tmp_path, monkeypatch) -> None:
        import httpx

        from dealerflow.web import vendor

        monkeypatch.setattr(vendor, "vendor_dir", lambda: tmp_path)
        payload = b"// fake library\n" + b"x" * 2000

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=payload)

        transport = httpx.MockTransport(handler)
        real_get = httpx.get
        monkeypatch.setattr(
            httpx, "get", lambda url, **kw: httpx.Client(transport=transport).get(url)
        )
        try:
            written = vendor.vendor_assets()
        finally:
            monkeypatch.setattr(httpx, "get", real_get)

        assert len(written) == len(vendor.ASSETS)
        assert vendor.assets_present()
        lock = (tmp_path / "assets.lock").read_text()
        assert "echarts.min.js" in lock

    def test_integrity_mismatch_aborts(self, tmp_path, monkeypatch) -> None:
        """Serving unexpected JavaScript from our own origin is worse than having no charts."""
        import httpx

        from dealerflow.errors import DealerflowError
        from dealerflow.web import vendor

        monkeypatch.setattr(vendor, "vendor_dir", lambda: tmp_path)
        tmp_path.mkdir(exist_ok=True)
        (tmp_path / "assets.lock").write_text(
            "0000000000000000000000000000000000000000000000000000000000000000  htmx.min.js\n"
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=b"different content" * 200)

        transport = httpx.MockTransport(handler)
        monkeypatch.setattr(
            httpx, "get", lambda url, **kw: httpx.Client(transport=transport).get(url)
        )
        with pytest.raises(DealerflowError, match="integrity check failed"):
            vendor.vendor_assets(force=True)

    def test_download_failure_is_actionable(self, tmp_path, monkeypatch) -> None:
        import httpx

        from dealerflow.errors import DealerflowError
        from dealerflow.web import vendor

        monkeypatch.setattr(vendor, "vendor_dir", lambda: tmp_path)

        def boom(url, **kw):
            raise httpx.ConnectError("no network")

        monkeypatch.setattr(httpx, "get", boom)
        with pytest.raises(DealerflowError, match="could not download"):
            vendor.vendor_assets(force=True)

    def test_assets_present_is_false_when_missing(self, tmp_path, monkeypatch) -> None:
        from dealerflow.web import vendor

        monkeypatch.setattr(vendor, "vendor_dir", lambda: tmp_path / "nothing")
        assert not vendor.assets_present()
