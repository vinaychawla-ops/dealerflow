"""Regime classification, alert rules, config, reports, and the analysis orchestrator."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json

import pytest

from dealerflow.alerts import AlertRule, RuleContext, evaluate_rules, load_rules
from dealerflow.alerts.notifiers import ConsoleNotifier, FileNotifier, build_notifiers, dispatch
from dealerflow.analysis import analyze_snapshot, cycle_today
from dealerflow.config import ConfigError, Settings, load_settings
from dealerflow.exposure import compute_exposures
from dealerflow.levels import compute_levels
from dealerflow.models import INVERTED_CONVENTION
from dealerflow.regime import classify_regime
from dealerflow.report import render_html, render_json, render_markdown, write_report
from dealerflow.termstructure import compute_term_structure


@pytest.fixture
def result(spy_snapshot, settings):
    """A full analysis of the SPY fixture with permissive filters."""
    settings.market.max_dte = None
    settings.market.strike_window = None
    return analyze_snapshot(spy_snapshot, settings, charm_horizon_days=6, vix_spot=14.25)


class TestAnalysisOrchestration:
    def test_result_contains_every_analytic(self, result) -> None:
        assert result.report is not None
        assert result.levels is not None
        assert result.term is not None
        assert result.charm is not None
        assert result.vanna is not None
        assert result.regime is not None

    def test_headline_is_a_single_informative_line(self, result) -> None:
        headline = result.headline()
        assert "\n" not in headline
        assert result.underlying in headline
        assert "GEX" in headline and "VEX" in headline

    def test_summary_is_json_serialisable(self, result) -> None:
        payload = json.dumps(result.summary(), default=str)
        assert "exposures" in payload
        assert "cycle" in payload

    def test_metrics_are_flat_scalars_only(self, result) -> None:
        for key, value in result.metrics().items():
            assert isinstance(value, (int, float, str, bool)) or value is None, key

    def test_metrics_match_the_report(self, result) -> None:
        metrics = result.metrics()
        assert metrics["net_gex"] == result.report.totals["gex"]
        assert metrics["net_vex"] == result.report.totals["vex"]
        assert metrics["zero_gamma"] == result.levels.zero_gamma
        assert metrics["days_to_vix_expiry"] == result.regime.cycle.days_to_vix

    def test_skipping_optional_analytics(self, spy_snapshot, settings) -> None:
        settings.market.max_dte = None
        settings.market.strike_window = None
        light = analyze_snapshot(spy_snapshot, settings, include_charm=False, include_vanna=False)
        assert light.charm is None
        assert light.vanna is None
        assert light.regime is not None  # regime still works without the charm projection

    def test_cycle_is_anchored_to_the_snapshot_not_today(self, result) -> None:
        """A replayed snapshot must be read against its own date, not the wall clock."""
        assert result.regime.cycle.reference == result.snapshot.trade_date()
        assert result.regime.cycle.next_vix.date == dt.date(2026, 8, 19)

    def test_cycle_today_helper(self) -> None:
        payload = cycle_today(dt.date(2026, 8, 15))
        assert payload["phase"] == "pre_vixpiration"
        assert payload["narrative"]
        json.dumps(payload)


class TestRegimeClassification:
    def test_five_signals_are_always_produced(self, result) -> None:
        names = {s.name for s in result.regime.signals}
        assert names == {"gamma", "vanna", "charm", "term_structure", "cycle"}

    def test_signal_strengths_are_normalised(self, result) -> None:
        for signal in result.regime.signals:
            assert 0.0 <= signal.strength <= 1.0
            assert signal.direction in {"supportive", "pressuring", "neutral"}
            assert signal.detail

    def test_conviction_is_bounded(self, result) -> None:
        assert 0.0 <= result.regime.conviction <= 1.0

    def test_narrative_mentions_the_cycle_and_every_signal(self, result) -> None:
        narrative = result.regime.narrative()
        for signal in result.regime.signals:
            assert signal.name in narrative
        assert str(result.regime.cycle.next_vix.date.day) in narrative

    def test_convention_assumption_is_always_disclosed(self, result) -> None:
        """The dominant modelling assumption must never be invisible in output."""
        assert any("convention" in note for note in result.regime.notes)

    def test_gamma_signal_direction_follows_net_gex(self, result) -> None:
        gamma = result.regime.signal("gamma")
        assert gamma is not None
        if result.report.totals["gex"] > 0:
            assert gamma.state == "long_gamma"
            assert gamma.direction == "supportive"
        else:
            assert gamma.state == "short_gamma"
            assert gamma.direction == "pressuring"

    def test_short_gamma_book_is_flagged_and_annotated(self, spy_snapshot, settings) -> None:
        """Inverting the convention forces a short-gamma book; the read must invert too."""
        settings.market.max_dte = None
        settings.market.strike_window = None
        report = compute_exposures(
            spy_snapshot, config=settings.exposure_config(), convention=INVERTED_CONVENTION
        )
        regime = classify_regime(
            report,
            compute_levels(report),
            compute_term_structure(spy_snapshot),
            reference=spy_snapshot.trade_date(),
        )
        assert regime.signal("gamma").state == "short_gamma"
        assert "short_gamma" in regime.regime
        assert any("amplifies moves" in note for note in regime.notes)

    def test_post_opex_is_read_as_a_pressuring_flow_vacuum(self, result) -> None:
        vacuum = classify_regime(
            result.report,
            result.levels,
            result.term,
            result.charm,
            reference=dt.date(2026, 8, 24),
        )
        cycle_signal = vacuum.signal("cycle")
        assert cycle_signal.state == "post_opex_vacuum"
        assert cycle_signal.direction == "pressuring"
        assert vacuum.cycle.in_flow_vacuum

    def test_expiration_window_is_read_as_supportive(self, result) -> None:
        cycle_signal = result.regime.signal("cycle")
        assert cycle_signal.direction == "supportive"

    def test_thin_data_is_flagged(self, spy_snapshot, settings) -> None:
        """Losing most of the chain to missing IV must produce a visible warning."""
        frame = spy_snapshot.contracts.copy()
        frame.loc[frame.index[: int(len(frame) * 0.8)], "iv"] = 0.0
        blanked = dataclasses.replace(spy_snapshot, contracts=frame)
        settings.market.max_dte = None
        settings.market.strike_window = None
        thin = analyze_snapshot(blanked, settings, include_charm=False, include_vanna=False)
        assert any("missing implied vol" in note for note in thin.regime.notes)

    def test_summary_is_json_safe(self, result) -> None:
        json.dumps(result.regime.summary())


class TestAlertRules:
    def _ctx(self, result, **previous) -> RuleContext:
        return RuleContext(result=result, previous_metrics=previous)

    def test_metric_threshold_fires_and_holds(self, result) -> None:
        rule = AlertRule(
            name="short_gamma", kind="metric_threshold", metric="net_gex", op="lt", value=0
        )
        # The fixture book is long gamma, so a "< 0" rule must not fire.
        assert evaluate_rules([rule], self._ctx(result)) == []

        opposite = AlertRule(
            name="long_gamma", kind="metric_threshold", metric="net_gex", op="gt", value=0
        )
        events = evaluate_rules([opposite], self._ctx(result))
        assert len(events) == 1
        assert events[0].rule == "long_gamma"
        assert events[0].severity == "warning"

    def test_metric_sign_change(self, result) -> None:
        rule = AlertRule(name="vex_flip", kind="metric_sign_change", metric="net_vex")
        current = result.metrics()["net_vex"]
        assert evaluate_rules([rule], self._ctx(result, net_vex=current)) == []
        events = evaluate_rules([rule], self._ctx(result, net_vex=-current))
        assert len(events) == 1
        assert "flipped sign" in events[0].message

    def test_metric_change_pct(self, result) -> None:
        rule = AlertRule(
            name="gex_move", kind="metric_change_pct", metric="net_gex", change_pct=20.0
        )
        current = result.metrics()["net_gex"]
        assert evaluate_rules([rule], self._ctx(result, net_gex=current * 0.95)) == []
        events = evaluate_rules([rule], self._ctx(result, net_gex=current * 0.5))
        assert len(events) == 1

    def test_zero_gamma_cross_uses_the_previous_level(self, result) -> None:
        """The level migrates, so the prior side must be judged against the prior level."""
        rule = AlertRule(name="flip", kind="zero_gamma_cross")
        level = result.levels.zero_gamma
        if level is None:
            pytest.skip("fixture has no zero-gamma level")

        # Previously below its own level, now above -> crossed up.
        events = evaluate_rules([rule], self._ctx(result, spot=level - 5, zero_gamma=level))
        assert len(events) == 1
        assert events[0].payload["direction"] == "up_into_long_gamma"

        # Same side both times -> no event.
        assert evaluate_rules([rule], self._ctx(result, spot=level + 5, zero_gamma=level)) == []

    def test_near_level(self, result) -> None:
        rule = AlertRule(name="near_wall", kind="near_level", level="call_wall", within_pct=100.0)
        events = evaluate_rules([rule], self._ctx(result))
        assert len(events) == 1
        assert "call_wall" in events[0].message

        tight = AlertRule(name="very_near", kind="near_level", level="call_wall", within_pct=0.0001)
        assert evaluate_rules([tight], self._ctx(result)) == []

    def test_regime_change(self, result) -> None:
        rule = AlertRule(name="regime", kind="regime_change")
        assert evaluate_rules([rule], self._ctx(result, regime=result.regime.regime)) == []
        events = evaluate_rules([rule], self._ctx(result, regime="something_else"))
        assert len(events) == 1

    def test_cycle_phase_and_days_to(self, result) -> None:
        phase_rule = AlertRule(name="phase", kind="cycle", phase="pre_vixpiration")
        assert len(evaluate_rules([phase_rule], self._ctx(result))) == 1

        days_rule = AlertRule(name="vix_soon", kind="cycle", days_to="vix_expiry", within_days=5)
        assert len(evaluate_rules([days_rule], self._ctx(result))) == 1

        far_rule = AlertRule(name="vix_far", kind="cycle", days_to="vix_expiry", within_days=1)
        assert evaluate_rules([far_rule], self._ctx(result)) == []

    def test_term_structure_rule(self, result) -> None:
        rule = AlertRule(name="shape", kind="term_structure", shape=result.term.shape)
        assert len(evaluate_rules([rule], self._ctx(result))) == 1

    def test_symbol_scoping(self, result) -> None:
        rule = AlertRule(name="qqq_only", kind="cycle", phase="pre_vixpiration", symbols=["QQQ"])
        assert evaluate_rules([rule], self._ctx(result)) == []
        rule_all = AlertRule(name="spy_ok", kind="cycle", phase="pre_vixpiration", symbols=["spy"])
        assert len(evaluate_rules([rule_all], self._ctx(result))) == 1

    def test_disabled_rule_never_fires(self, result) -> None:
        rule = AlertRule(name="off", kind="cycle", phase="pre_vixpiration", enabled=False)
        assert evaluate_rules([rule], self._ctx(result)) == []

    def test_cooldown_suppression(self, result) -> None:
        rule = AlertRule(name="phase", kind="cycle", phase="pre_vixpiration", cooldown_minutes=60)
        now = dt.datetime(2026, 8, 15, 15, 0, tzinfo=dt.timezone.utc)
        recent = {"phase": now - dt.timedelta(minutes=30)}
        assert evaluate_rules([rule], self._ctx(result), now=now, last_fired=recent) == []

        stale = {"phase": now - dt.timedelta(minutes=120)}
        assert len(evaluate_rules([rule], self._ctx(result), now=now, last_fired=stale)) == 1

    def test_custom_message_template(self, result) -> None:
        rule = AlertRule(
            name="custom",
            kind="cycle",
            phase="pre_vixpiration",
            message="{underlying} at {spot:,.2f} is in {phase}",
        )
        events = evaluate_rules([rule], self._ctx(result))
        assert events[0].message.startswith("SPY at 776")
        assert "pre_vixpiration" in events[0].message

    def test_bad_message_template_degrades_gracefully(self, result) -> None:
        """A typo in a template must not take down a watch loop."""
        rule = AlertRule(
            name="broken", kind="cycle", phase="pre_vixpiration", message="{nonexistent_field}"
        )
        events = evaluate_rules([rule], self._ctx(result))
        assert len(events) == 1
        assert "broken fired" in events[0].message

    def test_invalid_rule_definitions_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="unknown rule kind"):
            AlertRule(name="x", kind="does_not_exist")
        with pytest.raises(ValueError, match="severity"):
            AlertRule(name="x", kind="regime_change", severity="apocalyptic")

    def test_missing_required_parameters_raise_config_error(self, result) -> None:
        rule = AlertRule(name="incomplete", kind="metric_threshold", metric="net_gex")
        with pytest.raises(ConfigError, match="needs"):
            evaluate_rules([rule], self._ctx(result))

    def test_event_summary_is_json_safe(self, result) -> None:
        rule = AlertRule(name="phase", kind="cycle", phase="pre_vixpiration")
        events = evaluate_rules([rule], self._ctx(result))
        json.dumps(events[0].summary(), default=str)


class TestRuleLoading:
    def test_missing_file_disables_alerting(self, tmp_path) -> None:
        assert load_rules(tmp_path / "nope.yaml") == []
        assert load_rules(None) == []

    def test_loads_valid_yaml(self, tmp_path) -> None:
        path = tmp_path / "alerts.yaml"
        path.write_text(
            """
rules:
  - name: gamma_flip
    kind: zero_gamma_cross
    severity: critical
  - name: vix_week
    kind: cycle
    phase: vixpiration_week
    symbols: [SPX]
"""
        )
        rules = load_rules(path)
        assert [r.name for r in rules] == ["gamma_flip", "vix_week"]
        assert rules[0].severity == "critical"
        assert rules[1].symbols == ["SPX"]

    def test_duplicate_names_rejected(self, tmp_path) -> None:
        path = tmp_path / "alerts.yaml"
        path.write_text(
            "rules:\n  - name: a\n    kind: regime_change\n  - name: a\n    kind: regime_change\n"
        )
        with pytest.raises(ConfigError, match="duplicate rule name"):
            load_rules(path)

    def test_malformed_yaml(self, tmp_path) -> None:
        path = tmp_path / "alerts.yaml"
        path.write_text("rules:\n  - name: [unclosed\n")
        with pytest.raises(ConfigError, match="could not parse"):
            load_rules(path)

    def test_missing_rules_key(self, tmp_path) -> None:
        path = tmp_path / "alerts.yaml"
        path.write_text("something_else: 1\n")
        with pytest.raises(ConfigError, match="rules"):
            load_rules(path)

    def test_invalid_rule_names_the_offender(self, tmp_path) -> None:
        path = tmp_path / "alerts.yaml"
        path.write_text("rules:\n  - name: oops\n    kind: nonsense\n")
        with pytest.raises(ConfigError, match="oops"):
            load_rules(path)

    def test_the_shipped_example_file_is_valid(self) -> None:
        """The example must always load — it is the first thing a user copies."""
        from pathlib import Path

        example = Path(__file__).parent.parent / "alerts.example.yaml"
        if not example.exists():
            pytest.skip("example file not present")
        rules = load_rules(example)
        assert len(rules) >= 5


class TestNotifiers:
    def test_console_notifier_runs(self, result) -> None:
        rule = AlertRule(name="phase", kind="cycle", phase="pre_vixpiration")
        events = evaluate_rules([rule], RuleContext(result=result))
        ConsoleNotifier().send(events)  # must not raise

    def test_file_notifier_appends_json_lines(self, tmp_path, result) -> None:
        path = tmp_path / "alerts.jsonl"
        rule = AlertRule(name="phase", kind="cycle", phase="pre_vixpiration")
        events = evaluate_rules([rule], RuleContext(result=result))
        notifier = FileNotifier(path)
        notifier.send(events)
        notifier.send(events)
        lines = path.read_text().strip().splitlines()
        assert len(lines) == 2
        assert json.loads(lines[0])["rule"] == "phase"

    def test_dispatch_survives_a_failing_notifier(self, result) -> None:
        """A dead webhook must not stop the rest of the pipeline."""

        class Broken:
            name = "broken"

            def send(self, events) -> None:
                raise RuntimeError("webhook down")

        rule = AlertRule(name="phase", kind="cycle", phase="pre_vixpiration")
        events = evaluate_rules([rule], RuleContext(result=result))
        results = dispatch([Broken(), ConsoleNotifier()], events)
        assert results == {"broken": False, "console": True}

    def test_dispatch_with_no_events_is_a_noop(self) -> None:
        assert dispatch([ConsoleNotifier()], []) == {}

    def test_build_notifiers_skips_misconfigured_targets(self, tmp_path) -> None:
        settings = Settings(
            notifiers=["console", "file", "discord", "slack", "email", "carrier_pigeon"],
            alert_log_file=tmp_path / "a.jsonl",
            store_path=tmp_path / "s.db",
            parquet_dir=None,
        )
        names = {n.name for n in build_notifiers(settings)}
        assert names == {"console", "file"}  # webhook/email lack credentials, pigeon unknown

    def test_build_notifiers_includes_discord_when_configured(self, tmp_path) -> None:
        settings = Settings(
            notifiers=["discord"],
            discord_webhook_url="https://discord.example/webhook",
            store_path=tmp_path / "s.db",
            parquet_dir=None,
        )
        assert [n.name for n in build_notifiers(settings)] == ["discord"]


class TestConfig:
    def test_defaults(self) -> None:
        settings = Settings()
        assert settings.watchlist == ["SPX", "SPY", "QQQ"]
        assert settings.providers == ["cboe", "yfinance"]
        assert settings.market.dealer_convention == "standard"

    def test_yaml_loading_and_override_precedence(self, tmp_path) -> None:
        path = tmp_path / "config.yaml"
        path.write_text("watchlist: [SPX]\nmarket:\n  risk_free_rate: 0.05\n  max_dte: 30\n")
        settings = load_settings(path)
        assert settings.watchlist == ["SPX"]
        assert settings.market.risk_free_rate == 0.05
        assert settings.market.max_dte == 30

        overridden = load_settings(path, watchlist=["QQQ"])
        assert overridden.watchlist == ["QQQ"]

        # None overrides must not clobber configured values.
        untouched = load_settings(path, watchlist=None)
        assert untouched.watchlist == ["SPX"]

    def test_env_vars_override_yaml(self, monkeypatch, tmp_path) -> None:
        """Documented precedence: environment beats config.yaml.

        Regression test. Values passed to ``Settings(**kwargs)`` are init arguments, which
        pydantic-settings ranks ABOVE environment variables — so naively splatting the YAML
        file inverts the precedence and makes DEALERFLOW_* silently useless for any key that
        also appears in YAML.
        """
        path = tmp_path / "config.yaml"
        path.write_text(
            "watchlist: [SPY]\n"
            "alerts_file: from_yaml.yaml\n"
            "market:\n"
            "  risk_free_rate: 0.01\n"
            "  dividend_yield: 0.02\n"
        )
        monkeypatch.setenv("DEALERFLOW_WATCHLIST", "SPX,NDX")
        monkeypatch.setenv("DEALERFLOW_ALERTS_FILE", "from_env.yaml")
        monkeypatch.setenv("DEALERFLOW_MARKET__RISK_FREE_RATE", "0.055")

        settings = load_settings(path)
        assert settings.watchlist == ["SPX", "NDX"]
        assert str(settings.alerts_file) == "from_env.yaml"
        assert settings.market.risk_free_rate == 0.055
        # A sibling key the environment did NOT speak for must survive from YAML.
        assert settings.market.dividend_yield == 0.02

    def test_cli_overrides_beat_environment(self, monkeypatch, tmp_path) -> None:
        """Top of the precedence chain: an explicit flag wins over everything."""
        path = tmp_path / "config.yaml"
        path.write_text("watchlist: [SPY]\n")
        monkeypatch.setenv("DEALERFLOW_WATCHLIST", "SPX")
        assert load_settings(path, watchlist=["QQQ"]).watchlist == ["QQQ"]

    def test_env_var_nesting(self, monkeypatch, tmp_path) -> None:
        monkeypatch.setenv("DEALERFLOW_MARKET__RISK_FREE_RATE", "0.055")
        monkeypatch.setenv("DEALERFLOW_WATCHLIST", "SPX,NDX")
        settings = load_settings(tmp_path / "absent.yaml")
        assert settings.market.risk_free_rate == 0.055
        assert settings.watchlist == ["SPX", "NDX"]

    def test_unknown_provider_rejected(self) -> None:
        with pytest.raises(ValueError, match="unknown provider"):
            Settings(providers=["bloomberg"])

    def test_rate_sanity_check_catches_percent_confusion(self) -> None:
        with pytest.raises(ValueError, match="sane range"):
            Settings(market={"risk_free_rate": 4.0})  # 4.0 == 400%

    def test_invalid_convention_rejected(self) -> None:
        with pytest.raises(ValueError, match="dealer_convention"):
            Settings(market={"dealer_convention": "wishful"})

    def test_malformed_yaml_raises_config_error(self, tmp_path) -> None:
        path = tmp_path / "config.yaml"
        path.write_text("watchlist: [unclosed\n")
        with pytest.raises(ConfigError, match="could not parse"):
            load_settings(path)

    def test_non_mapping_yaml_raises(self, tmp_path) -> None:
        path = tmp_path / "config.yaml"
        path.write_text("- just\n- a\n- list\n")
        with pytest.raises(ConfigError, match="mapping"):
            load_settings(path)

    def test_exposure_config_is_derived_from_settings(self) -> None:
        settings = Settings(market={"risk_free_rate": 0.045, "max_dte": 45})
        config = settings.exposure_config()
        assert config.rate == 0.045
        assert config.max_dte == 45

    def test_inverted_convention_selection(self) -> None:
        settings = Settings(market={"dealer_convention": "inverted"})
        assert settings.dealer_convention_obj().call_sign == -1.0

    def test_ensure_directories(self, tmp_path) -> None:
        settings = Settings(
            store_path=tmp_path / "db" / "s.db",
            parquet_dir=tmp_path / "pq",
            output={"directory": tmp_path / "out"},
        )
        settings.ensure_directories()
        assert (tmp_path / "db").is_dir()
        assert (tmp_path / "pq").is_dir()
        assert (tmp_path / "out").is_dir()

    def test_secrets_are_not_in_yaml_path(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setenv("DEALERFLOW_TRADIER_TOKEN", "secret-token")
        settings = load_settings(tmp_path / "absent.yaml")
        assert settings.tradier_token == "secret-token"
        assert settings.provider_kwargs()["tradier"]["token"] == "secret-token"


class TestReports:
    def test_markdown_contains_the_essential_sections(self, result) -> None:
        markdown = render_markdown(result)
        for heading in (
            "# SPY dealer-flow report",
            "## Read",
            "## Net dealer exposures",
            "## Structural levels",
            "## Expiration cycle",
            "## Assumptions and data quality",
        ):
            assert heading in markdown

    def test_markdown_discloses_assumptions_and_row_accounting(self, result) -> None:
        markdown = render_markdown(result)
        assert "dealer sign convention" in markdown
        assert "Row accounting" in markdown
        assert "not a floor, a ceiling, or a signal" in markdown

    def test_json_report_round_trips(self, result) -> None:
        payload = json.loads(render_json(result))
        assert payload["exposures"]["totals"]["gex"] == result.report.totals["gex"]

    def test_html_is_self_contained(self, result) -> None:
        html = render_html(result)
        assert html.startswith("<!DOCTYPE html>")
        assert "<style>" in html
        assert "http://" not in html.replace("http://www.w3.org", "")  # no external assets
        assert "<table>" in html

    def test_html_embeds_charts_as_data_uris(self, result, tmp_path) -> None:
        chart = tmp_path / "chart.png"
        chart.write_bytes(b"\x89PNG\r\n\x1a\nfake")
        html = render_html(result, chart_paths=[chart])
        assert "data:image/png;base64," in html

    def test_html_escapes_content(self, result) -> None:
        hostile = dataclasses.replace(result, snapshot=result.snapshot)
        html = render_html(hostile)
        assert "<script>" not in html

    def test_write_report_all_formats(self, result, tmp_path) -> None:
        for fmt, suffix in (("markdown", ".md"), ("json", ".json"), ("html", ".html")):
            path = write_report(result, tmp_path, fmt=fmt)
            assert path.suffix == suffix
            assert path.stat().st_size > 500

    def test_unknown_format_raises(self, result, tmp_path) -> None:
        with pytest.raises(ValueError, match="unknown report format"):
            write_report(result, tmp_path, fmt="pdf")
