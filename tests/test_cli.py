"""CLI smoke tests.

Every command is invoked end to end against the offline ``fixture`` provider, so the suite
never touches the network. These are deliberately shallow assertions on content but strict on
**exit codes** — the most common CLI regression is an unhandled exception that turns a clean
error message into a traceback and a nonzero exit where none was warranted.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from dealerflow.cli import app

runner = CliRunner()


def _quiet_runner() -> CliRunner:
    """A runner that keeps stderr OUT of stdout.

    ``CliRunner`` merges the two streams by default (click < 8.2), which would make the
    ``--json`` assertion fail on log lines that the real CLI correctly sends to stderr.
    """
    try:
        return CliRunner(mix_stderr=False)  # type: ignore[call-arg]
    except TypeError:  # click >= 8.2 separates the streams natively
        return CliRunner()


@pytest.fixture
def config_file(tmp_path: Path, fixtures_dir: Path) -> Path:
    """A config that routes every command at the offline fixture chain."""
    path = tmp_path / "config.yaml"
    path.write_text(
        f"""
watchlist: [SPY]
providers: [fixture]
fixture_path: {fixtures_dir / "cboe_spy.json"}
store_path: {tmp_path / "test.db"}
parquet_dir: null
alerts_file: null
notifiers: []
market:
  max_dte: null
  strike_window: null
output:
  directory: {tmp_path / "output"}
  write_charts: false
"""
    )
    return path


def invoke(config_file: Path, *args: str):
    return runner.invoke(app, ["--config", str(config_file), *args])


class TestBasics:
    def test_version(self) -> None:
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        assert "dealerflow" in result.stdout

    def test_help_lists_every_command(self) -> None:
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        for command in ("analyze", "snapshot", "levels", "charm-decay", "watch", "calendar"):
            assert command in result.stdout

    def test_bare_invocation_shows_help(self) -> None:
        result = runner.invoke(app, [])
        assert "Usage" in result.stdout


class TestAnalyze:
    def test_analyze_prints_a_full_read(self, config_file) -> None:
        result = invoke(config_file, "analyze", "SPY", "--no-charts")
        assert result.exit_code == 0, result.stdout
        for expected in (
            "SPY",
            "Net dealer exposures",
            "GEX",
            "VEX",
            "CHEX",
            "Structural levels",
            "Signals",
            "Charm projection",
        ):
            assert expected in result.stdout

    def test_analyze_json_output_is_parseable(self, config_file) -> None:
        """stdout must be pure JSON so `dealerflow analyze --json | jq` works."""
        result = _quiet_runner().invoke(
            app, ["--config", str(config_file), "analyze", "SPY", "--json", "--no-charts"]
        )
        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert payload["snapshot"]["underlying"] == "SPY"
        assert "exposures" in payload and "regime" in payload

    def test_analyze_discloses_row_accounting(self, config_file) -> None:
        result = invoke(config_file, "analyze", "SPY", "--no-charts")
        assert "rows:" in result.stdout
        assert "no IV" in result.stdout

    def test_analyze_writes_a_report(self, config_file, tmp_path) -> None:
        result = invoke(config_file, "analyze", "SPY", "--no-charts", "--report", "markdown")
        assert result.exit_code == 0
        assert list((tmp_path / "output").glob("SPY_*.md"))

    def test_analyze_unknown_symbol_fails_cleanly(
        self, config_file, fixtures_dir, tmp_path
    ) -> None:
        """A symbol with no data must give an error line and exit 1 — never a traceback.

        Points the fixture provider at a *directory*, where a symbol lookup can genuinely
        miss (a single fixture file is returned for any symbol, so it could never fail).
        """
        config_file.write_text(
            config_file.read_text().replace(
                f"fixture_path: {fixtures_dir / 'cboe_spy.json'}",
                f"fixture_path: {fixtures_dir}",
            )
        )
        result = invoke(config_file, "analyze", "NOSUCHTICKER", "--no-charts")
        assert result.exit_code == 1
        assert "error:" in result.stdout
        assert "Traceback" not in result.stdout

    def test_analyze_without_store(self, config_file, tmp_path) -> None:
        result = invoke(config_file, "analyze", "SPY", "--no-charts", "--no-store")
        assert result.exit_code == 0
        assert not (tmp_path / "test.db").exists()


class TestOtherCommands:
    def test_snapshot_stores_the_chain(self, config_file, tmp_path) -> None:
        result = invoke(config_file, "snapshot", "SPY")
        assert result.exit_code == 0
        assert "SPY" in result.stdout
        assert (tmp_path / "test.db").exists()

    def test_snapshot_uses_the_watchlist_by_default(self, config_file) -> None:
        result = invoke(config_file, "snapshot")
        assert result.exit_code == 0
        assert "SPY" in result.stdout

    def test_levels(self, config_file) -> None:
        result = invoke(config_file, "levels", "SPY")
        assert result.exit_code == 0
        assert "zero gamma" in result.stdout
        assert "call wall" in result.stdout

    def test_charm_decay(self, config_file) -> None:
        result = invoke(config_file, "charm-decay", "SPY", "--days", "5", "--no-chart")
        assert result.exit_code == 0
        assert "charm flow" in result.stdout.lower()
        assert "Settlement runoff" in result.stdout or "settlement" in result.stdout.lower()

    def test_vanna_scenarios(self, config_file) -> None:
        result = invoke(config_file, "vanna-scenarios", "SPY", "--no-chart")
        assert result.exit_code == 0
        assert "IV shift" in result.stdout
        assert "Linear estimate" in result.stdout

    def test_vanna_scenarios_with_adv(self, config_file) -> None:
        result = invoke(config_file, "vanna-scenarios", "SPY", "--no-chart", "--adv", "5e10")
        assert result.exit_code == 0
        assert "ADV" in result.stdout

    def test_calendar_needs_no_market_data(self, config_file) -> None:
        result = invoke(config_file, "calendar", "--months", "2", "--start", "2026-08-15")
        assert result.exit_code == 0
        assert "VIX expiration" in result.stdout
        assert "2026-08-19" in result.stdout
        assert "pre_vixpiration" in result.stdout

    def test_calendar_rejects_a_bad_date(self, config_file) -> None:
        result = invoke(config_file, "calendar", "--start", "15/08/2026")
        assert result.exit_code == 1
        assert "YYYY-MM-DD" in result.stdout

    def test_report_html(self, config_file, tmp_path) -> None:
        result = invoke(config_file, "report", "SPY", "--format", "html", "--no-charts")
        assert result.exit_code == 0
        files = list((tmp_path / "output").glob("SPY_*.html"))
        assert files
        assert files[0].read_text().startswith("<!DOCTYPE html>")

    def test_report_rejects_unknown_format(self, config_file) -> None:
        result = invoke(config_file, "report", "SPY", "--format", "pdf", "--no-charts")
        assert result.exit_code == 1

    def test_strategy_proposes_or_declines_cleanly(self, config_file) -> None:
        """Must exit 0 whether or not candidates exist, and always print the disclaimer."""
        result = invoke(
            config_file, "strategy", "SPY", "--no-charts", "--dte", "2", "--min-oi", "0"
        )
        assert result.exit_code == 0, result.stdout
        assert "the read these expressions are built on" in result.stdout
        if "No candidate structures" not in result.stdout:
            assert "capital at risk" in result.stdout
            assert "Thesis" in result.stdout
            assert "Thesis is void if" in result.stdout
            assert "not investment advice" in result.stdout.lower()

    def test_strategy_json_is_parseable(self, config_file) -> None:
        result = _quiet_runner().invoke(
            app,
            [
                "--config",
                str(config_file),
                "strategy",
                "SPY",
                "--json",
                "--no-charts",
                "--dte",
                "2",
                "--min-oi",
                "0",
            ],
        )
        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert payload["underlying"] == "SPY"
        assert "disclaimer" in payload
        assert "candidates" in payload
        for candidate in payload["candidates"]:
            assert "capital_at_risk" in candidate
            assert candidate["risks"]
            assert candidate["invalidation"]

    def test_strategy_never_emits_position_sizing(self, config_file) -> None:
        """A sizing recommendation is out of scope by design; guard against it creeping in."""
        result = invoke(
            config_file, "strategy", "SPY", "--no-charts", "--dte", "2", "--min-oi", "0"
        )
        lowered = result.stdout.lower()
        for forbidden in (
            "contracts to trade",
            "recommended size",
            "% of your account",
            "kelly",
            "position size:",
        ):
            assert forbidden not in lowered

    def test_strategy_with_impossible_liquidity_declines(self, config_file) -> None:
        result = invoke(config_file, "strategy", "SPY", "--no-charts", "--min-oi", "999999999")
        assert result.exit_code == 0
        assert "No candidate structures" in result.stdout

    def test_watch_once(self, config_file) -> None:
        """A single pass must complete and exit cleanly rather than blocking."""
        result = invoke(config_file, "watch", "SPY", "--once", "--no-charts")
        assert result.exit_code == 0


class TestStoreCommands:
    def test_store_info_on_an_empty_store(self, config_file) -> None:
        result = invoke(config_file, "store-info")
        assert result.exit_code == 0
        assert "snapshots" in result.stdout

    def test_history_with_no_data_is_a_helpful_message(self, config_file) -> None:
        result = invoke(config_file, "history", "SPY")
        assert result.exit_code == 0
        assert "no stored history" in result.stdout

    def test_history_after_analyze(self, config_file) -> None:
        invoke(config_file, "analyze", "SPY", "--no-charts")
        result = invoke(config_file, "history", "SPY")
        assert result.exit_code == 0
        assert "Net GEX" in result.stdout

    def test_oi_change_needs_two_sessions(self, config_file) -> None:
        invoke(config_file, "snapshot", "SPY")
        result = invoke(config_file, "oi-change", "SPY")
        assert result.exit_code == 0
        assert "two different sessions" in result.stdout

    def test_prune_requires_confirmation_or_yes(self, config_file) -> None:
        invoke(config_file, "snapshot", "SPY")
        result = invoke(config_file, "prune", "--days", "0", "--yes")
        assert result.exit_code == 0
        assert "removed" in result.stdout


class TestConfigCommands:
    def test_show_config_masks_secrets(self, config_file, monkeypatch) -> None:
        monkeypatch.setenv("DEALERFLOW_TRADIER_TOKEN", "super-secret")
        result = _quiet_runner().invoke(app, ["--config", str(config_file), "show-config"])
        assert result.exit_code == 0
        assert "super-secret" not in result.stdout
        assert "***set***" in result.stdout

    def test_check_rules_with_no_rules_file(self, config_file) -> None:
        result = invoke(config_file, "check-rules")
        assert result.exit_code == 0
        assert "no rules loaded" in result.stdout

    def test_check_rules_validates_a_real_file(self, config_file, tmp_path) -> None:
        rules = tmp_path / "alerts.yaml"
        rules.write_text(
            "rules:\n  - name: gamma_flip\n    kind: zero_gamma_cross\n    severity: critical\n"
        )
        config_file.write_text(
            config_file.read_text().replace("alerts_file: null", f"alerts_file: {rules}")
        )
        result = invoke(config_file, "check-rules")
        assert result.exit_code == 0
        assert "gamma_flip" in result.stdout
        assert "1 rule(s) valid" in result.stdout

    def test_check_rules_reports_a_bad_file(self, config_file, tmp_path) -> None:
        rules = tmp_path / "alerts.yaml"
        rules.write_text("rules:\n  - name: bad\n    kind: not_a_kind\n")
        config_file.write_text(
            config_file.read_text().replace("alerts_file: null", f"alerts_file: {rules}")
        )
        result = invoke(config_file, "check-rules")
        assert result.exit_code == 1
        assert "error:" in result.stdout

    def test_invalid_config_fails_cleanly(self, tmp_path) -> None:
        bad = tmp_path / "config.yaml"
        bad.write_text("providers: [bloomberg]\n")
        result = runner.invoke(app, ["--config", str(bad), "store-info"])
        assert result.exit_code == 1
        assert "error:" in result.stdout
        assert "Traceback" not in result.stdout


class TestChartRendering:
    def test_analyze_with_charts_writes_png_files(self, config_file, tmp_path) -> None:
        config_file.write_text(
            config_file.read_text().replace("write_charts: false", "write_charts: true")
        )
        result = invoke(config_file, "analyze", "SPY")
        assert result.exit_code == 0, result.stdout
        charts = list((tmp_path / "output").glob("*.png"))
        assert len(charts) >= 4
        assert all(c.stat().st_size > 5000 for c in charts)
