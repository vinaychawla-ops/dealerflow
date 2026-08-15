"""The monitoring loop: scheduled snapshots, analytics, alerts, and charts.

Design goals
------------
* **Market-hours aware.** A delayed feed does not update overnight, so off-hours ticks would
  re-store identical data and re-fire alerts on stale numbers. Ticks outside the session are
  skipped by default.
* **Open and close snapshots.** Charm-driven re-hedging concentrates at the start and end of
  the session, so those two moments get dedicated jobs regardless of the interval.
* **Never dies on one bad tick.** A provider outage, a malformed chain, or a failed webhook
  logs an error and the loop continues to the next tick. A monitor that exits at 10:15 and is
  discovered at 16:00 is worse than one that logs three failures.
* **Cooldowns survive restarts.** Cooldown state is read from the store, not held in memory,
  so restarting the process does not unleash a burst of duplicate alerts.

Run it with ``dealerflow watch``. Ctrl-C shuts down cleanly.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import signal
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .alerts import AlertEvent, RuleContext, build_notifiers, dispatch, evaluate_rules, load_rules
from .analysis import AnalysisResult, analyze
from .config import Settings
from .errors import DealerflowError
from .logging_setup import get_logger
from .marketcal import is_market_open, now_utc, to_eastern
from .store import SnapshotStore

__all__ = ["WatchRunner", "run_watch"]

log = get_logger(__name__)


class WatchRunner:
    """Executes one monitoring pass and holds the shared resources between ticks."""

    def __init__(
        self,
        settings: Settings,
        *,
        symbols: Optional[Sequence[str]] = None,
        render_charts: Optional[bool] = None,
        alerts_enabled: bool = True,
    ) -> None:
        self.settings = settings
        self.symbols = [s.upper() for s in (symbols or settings.watchlist)]
        self.render_charts = (
            settings.output.write_charts if render_charts is None else render_charts
        )
        self.store = SnapshotStore(settings.store_path, parquet_dir=settings.parquet_dir)
        self.rules = load_rules(settings.alerts_file) if alerts_enabled else []
        self.notifiers = build_notifiers(settings) if self.rules else []
        self.tick_count = 0
        self.error_count = 0

    # ------------------------------------------------------------------ one symbol
    def process_symbol(self, symbol: str, *, label: str = "interval") -> Optional[AnalysisResult]:
        """Fetch, analyse, alert and chart one underlying. Returns ``None`` on failure."""
        try:
            # Capture the previous snapshot's metrics BEFORE this fetch overwrites "latest",
            # so change-detection rules have a genuine prior state to compare against.
            previous_metrics = self._previous_metrics(symbol)

            result = analyze(
                symbol,
                self.settings,
                store=self.store,
                persist=True,
                charm_horizon_days=10,
            )
        except DealerflowError as exc:
            self.error_count += 1
            log.error("watch(%s): %s failed: %s", label, symbol, exc)
            return None
        except Exception as exc:
            self.error_count += 1
            log.exception("watch(%s): unexpected error on %s: %s", label, symbol, exc)
            return None

        log.info("%s", result.headline())

        if self.rules:
            self._fire_alerts(result, previous_metrics)

        if self.render_charts:
            self._render(result)

        return result

    def _previous_metrics(self, symbol: str) -> Dict[str, Any]:
        """Metrics from the most recent stored snapshot, for change-detection rules."""
        try:
            latest_id = self.store.latest_snapshot_id(symbol)
            if latest_id is None:
                return {}
            history = self.store.metric_history(
                symbol,
                [
                    "spot",
                    "zero_gamma",
                    "net_gex",
                    "net_vex",
                    "net_chex",
                    "regime",
                    "call_wall",
                    "put_wall",
                    "gamma_balance",
                    "front_atm_iv",
                ],
                limit=1,
            )
            if history.empty:
                return {}
            return dict(history.iloc[-1])
        except DealerflowError as exc:
            log.warning("could not read previous metrics for %s: %s", symbol, exc)
            return {}

    def _fire_alerts(self, result: AnalysisResult, previous_metrics: Dict[str, Any]) -> None:
        last_fired: Dict[str, dt.datetime] = {}
        for rule in self.rules:
            fired = self.store.last_alert_time(result.underlying, rule.name)
            if fired is not None:
                last_fired[rule.name] = fired

        events: List[AlertEvent] = evaluate_rules(
            self.rules,
            RuleContext(result=result, previous_metrics=previous_metrics),
            last_fired=last_fired,
        )
        if not events:
            return

        for event in events:
            self.store.record_alert(
                underlying=event.underlying,
                rule=event.rule,
                severity=event.severity,
                message=event.message,
                payload=event.payload,
                snapshot_id=result.snapshot_id,
                fired_at=event.fired_at,
            )
        delivery = dispatch(self.notifiers, events)
        failed = [name for name, ok in delivery.items() if not ok]
        if failed:
            log.warning("alert delivery failed for: %s", ", ".join(failed))

    def _render(self, result: AnalysisResult) -> None:
        try:
            from .charts import render_all

            render_all(
                result,
                out_dir=Path(self.settings.output.directory),
                theme=self.settings.output.chart_style,
                dpi=self.settings.output.chart_dpi,
            )
        except Exception as exc:  # charts are cosmetic; never fail a tick over them
            log.warning("chart rendering failed for %s: %s", result.underlying, exc)

    # ------------------------------------------------------------------ one tick
    def tick(self, *, label: str = "interval", force: bool = False) -> List[AnalysisResult]:
        """Run one pass across the watchlist."""
        moment = now_utc()
        if self.settings.watch.market_hours_only and not force and not is_market_open(moment):
            log.debug(
                "skipping %s tick at %s ET — market closed",
                label,
                to_eastern(moment).strftime("%Y-%m-%d %H:%M"),
            )
            return []

        self.tick_count += 1
        log.info(
            "--- %s tick #%d at %s ET (%d symbols)",
            label,
            self.tick_count,
            to_eastern(moment).strftime("%H:%M:%S"),
            len(self.symbols),
        )
        results: List[AnalysisResult] = []
        for symbol in self.symbols:
            result = self.process_symbol(symbol, label=label)
            if result is not None:
                results.append(result)
        return results


def run_watch(
    settings: Settings,
    *,
    symbols: Optional[Sequence[str]] = None,
    once: bool = False,
    force: bool = False,
) -> WatchRunner:
    """Start the monitoring loop.

    Parameters
    ----------
    once:
        Run a single pass and return — useful for cron-driven setups where the OS scheduler
        replaces APScheduler.
    force:
        Ignore the market-hours check. Needed for testing outside the session.

    Returns
    -------
    The :class:`WatchRunner`, so a caller can inspect tick/error counts after shutdown.
    """
    settings.ensure_directories()
    runner = WatchRunner(settings, symbols=symbols)

    if once:
        runner.tick(label="once", force=True)
        return runner

    from apscheduler.schedulers.background import BackgroundScheduler
    from apscheduler.triggers.cron import CronTrigger
    from apscheduler.triggers.interval import IntervalTrigger

    from .marketcal import EASTERN

    scheduler = BackgroundScheduler(timezone=EASTERN)
    watch_cfg = settings.watch

    scheduler.add_job(
        runner.tick,
        IntervalTrigger(minutes=watch_cfg.interval_minutes),
        kwargs={"label": "interval", "force": force},
        id="interval",
        max_instances=1,
        coalesce=True,  # a slow tick must not queue a backlog of stale runs
        misfire_grace_time=300,
    )

    if watch_cfg.snapshot_at_open:
        open_minute = 30 + watch_cfg.open_offset_minutes
        hour, minute = (9 + open_minute // 60), (open_minute % 60)
        scheduler.add_job(
            runner.tick,
            CronTrigger(day_of_week="mon-fri", hour=hour, minute=minute, timezone=EASTERN),
            kwargs={"label": "open"},
            id="open",
            max_instances=1,
            misfire_grace_time=600,
        )

    if watch_cfg.snapshot_at_close:
        close_minute = 60 - watch_cfg.close_offset_minutes
        hour, minute = (15, close_minute) if close_minute < 60 else (16, 0)
        scheduler.add_job(
            runner.tick,
            CronTrigger(day_of_week="mon-fri", hour=hour, minute=minute, timezone=EASTERN),
            kwargs={"label": "close"},
            id="close",
            max_instances=1,
            misfire_grace_time=600,
        )

    stop_event = threading.Event()

    def _shutdown(signum: int, _frame: Any) -> None:
        log.info("received signal %s — shutting down after %d ticks", signum, runner.tick_count)
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        # Installing a handler fails when not running on the main thread (e.g. a watch loop
        # driven from a notebook or an embedding application). Losing graceful shutdown there
        # is acceptable; refusing to start would not be.
        with contextlib.suppress(ValueError):
            signal.signal(sig, _shutdown)

    scheduler.start()
    log.info(
        "watching %s every %d min (market hours only: %s, open snapshot: %s, close snapshot: %s)",
        ", ".join(runner.symbols),
        watch_cfg.interval_minutes,
        watch_cfg.market_hours_only,
        watch_cfg.snapshot_at_open,
        watch_cfg.snapshot_at_close,
    )

    if watch_cfg.run_immediately:
        runner.tick(label="startup", force=force)

    try:
        while not stop_event.is_set():
            stop_event.wait(1.0)
    finally:
        scheduler.shutdown(wait=False)
        log.info("watch stopped after %d ticks, %d errors", runner.tick_count, runner.error_count)
    return runner
