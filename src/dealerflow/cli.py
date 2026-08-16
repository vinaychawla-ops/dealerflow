"""Command-line interface.

Every command shares the same global options (``--config``, ``--provider``, ``--log-level``)
and resolves configuration through :func:`dealerflow.config.load_settings`, so behaviour is
identical whether you drive it from the terminal, a VS Code launch config, or cron.

Run ``dealerflow --help`` for the command list, or ``dealerflow COMMAND --help`` for details.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import __version__
from .errors import DealerflowError
from .logging_setup import configure_logging, get_logger

app = typer.Typer(
    name="dealerflow",
    help=(
        "Monitor dealer hedging flow (GEX / VEX / CHEX) in equity index options.\n\n"
        "Start with:  dealerflow analyze SPX"
    ),
    add_completion=True,
    no_args_is_help=True,
    rich_markup_mode="rich",
)
console = Console()
log = get_logger(__name__)

# Shared state populated by the root callback.
_STATE: Dict[str, Any] = {"config": None, "log_level": "INFO", "log_format": "console"}


def _settings(**overrides: Any) -> Any:
    from .config import load_settings

    settings = load_settings(_STATE.get("config"), **overrides)
    configure_logging(
        _STATE.get("log_level") or settings.log_level,
        log_format=_STATE.get("log_format") or settings.log_format,
        log_file=settings.log_file,
    )
    return settings


def _fail(exc: Exception, hint: Optional[str] = None) -> None:
    """Print a clean error and exit non-zero. No tracebacks for expected failures."""
    console.print(f"[bold red]error:[/bold red] {exc}")
    if hint:
        console.print(f"[dim]hint: {hint}[/dim]")
    raise typer.Exit(code=1)


def _money(value: Optional[float], unit: str = "bn") -> str:
    if value is None:
        return "—"
    div = 1e9 if unit == "bn" else 1e6
    return f"{value / div:+,.2f}{unit}"


@app.callback(invoke_without_command=True)
def main(
    config: Optional[Path] = typer.Option(
        None, "--config", "-c", help="Path to config.yaml (default: ./config.yaml)."
    ),
    log_level: Optional[str] = typer.Option(
        None, "--log-level", help="DEBUG, INFO, WARNING, or ERROR."
    ),
    log_format: Optional[str] = typer.Option(
        None, "--log-format", help="console (human) or json (structured)."
    ),
    version: bool = typer.Option(False, "--version", "-V", help="Print version and exit."),
) -> None:
    """Global options."""
    if version:
        console.print(f"dealerflow {__version__}")
        raise typer.Exit()
    _STATE["config"] = config
    _STATE["log_level"] = log_level
    _STATE["log_format"] = log_format


# --------------------------------------------------------------------------- analyze
@app.command()
def analyze(
    symbol: str = typer.Argument(..., help="Underlying ticker, e.g. SPX, SPY, QQQ."),
    provider: Optional[str] = typer.Option(
        None, "--provider", "-p", help="Force one provider (cboe, yfinance, tradier, polygon)."
    ),
    charm_days: int = typer.Option(
        10, "--charm-days", help="Calendar days for the charm decay projection."
    ),
    charts: bool = typer.Option(True, "--charts/--no-charts", help="Render charts."),
    store: bool = typer.Option(
        True, "--store/--no-store", help="Persist the snapshot and metrics."
    ),
    report_format: Optional[str] = typer.Option(
        None, "--report", "-r", help="Also write a report: markdown, json, or html."
    ),
    json_out: bool = typer.Option(False, "--json", help="Print the full summary as JSON."),
) -> None:
    """Fetch a chain and print a complete dealer-flow read."""
    from .analysis import analyze as run_analysis

    try:
        settings = _settings()
        settings.ensure_directories()
        result = run_analysis(
            symbol,
            settings,
            provider=provider,
            persist=store,
            charm_horizon_days=charm_days,
        )
    except DealerflowError as exc:
        _fail(exc, "try --provider cboe, or check the symbol spelling")
        return

    if json_out:
        # Plain stdout write: Rich would add ANSI colour and may soft-wrap long lines, both
        # of which break `... --json | jq`.
        typer.echo(json.dumps(result.summary(), indent=2, default=str))
        return

    _print_analysis(result)

    chart_paths: List[Path] = []
    if charts and settings.output.write_charts:
        from .charts import render_all

        rendered = render_all(
            result,
            out_dir=settings.output.directory,
            theme=settings.output.chart_style,
            dpi=settings.output.chart_dpi,
        )
        chart_paths = list(rendered.values())
        console.print(f"\n[dim]charts →[/dim] {settings.output.directory}")
        for name, path in rendered.items():
            console.print(f"  [dim]{name:18}[/dim] {path.name}")

    if report_format:
        from .report import write_report

        try:
            path = write_report(
                result, settings.output.directory, fmt=report_format, chart_paths=chart_paths
            )
        except ValueError as exc:
            _fail(exc)
            return
        console.print(f"\n[dim]report →[/dim] {path}")


def _print_analysis(result: Any) -> None:
    """Render an analysis to the console."""
    regime = result.regime
    console.print()
    console.print(
        Panel(
            f"[bold]{result.underlying}[/bold]  {result.spot:,.2f}\n"
            f"[bold cyan]{regime.regime.replace('_', ' ')}[/bold cyan] — flow bias "
            f"[bold]{regime.bias}[/bold], conviction {regime.conviction:.0%}\n\n"
            f"{regime.cycle.narrative()}",
            title=f"{result.as_of:%Y-%m-%d %H:%M} UTC · {result.snapshot.source} · "
            f"{len(result.report.contracts):,} contracts",
            border_style="cyan",
        )
    )

    totals = result.report.totals
    gross = result.report.gross
    exposures = Table(title="Net dealer exposures", title_justify="left", header_style="dim")
    exposures.add_column("Metric")
    exposures.add_column("Net", justify="right")
    exposures.add_column("Gross", justify="right")
    exposures.add_column("Unit", style="dim")
    for key, unit in (
        ("dex", "$ of dealer delta"),
        ("gex", "per 1% move in spot"),
        ("vex", "per 1 vol point of IV"),
        ("chex", "per calendar day"),
    ):
        colour = "green" if totals[key] >= 0 else "red"
        exposures.add_row(
            key.upper(),
            f"[{colour}]{_money(totals[key])}[/{colour}]",
            _money(gross[key]),
            unit,
        )
    console.print(exposures)
    console.print(
        f"[dim]gamma balance[/dim] {result.report.gamma_balance:+.2f}   "
        f"[dim]vanna balance[/dim] {result.report.vanna_balance:+.2f}   "
        f"[dim](net/gross, −1 to +1)[/dim]"
    )

    levels = Table(title="Structural levels", title_justify="left", header_style="dim")
    levels.add_column("Level")
    levels.add_column("Price", justify="right")
    levels.add_column("Distance", justify="right")
    lv = result.levels
    for name, value in (
        ("zero gamma", lv.zero_gamma),
        ("call wall", lv.call_wall),
        ("put wall", lv.put_wall),
        ("vanna flip", lv.vanna_flip),
        ("max pain", lv.max_pain),
        ("front magnet", lv.magnet),
    ):
        distance = lv.distance_pct(value)
        levels.add_row(
            name,
            f"{value:,.2f}" if value is not None else "—",
            f"{distance:+.2f}%" if distance is not None else "—",
        )
    console.print(levels)

    if result.charm is not None:
        charm = result.charm
        summary = charm.summary()
        console.print(
            f"\n[bold]Charm projection[/bold] ({charm.horizon_days} calendar days, "
            f"spot and IV held fixed)\n"
            f"  cumulative mechanical dealer {summary['direction']}: "
            f"[{'green' if charm.total_flow > 0 else 'red'}]{_money(charm.total_flow)}[/]"
            f"  ({summary['total_flow_pct_of_delta']}% of book delta), "
            f"peak {summary['peak_day']['date'] if summary['peak_day'] else 'n/a'}"
        )

    if result.vanna is not None:
        v = result.vanna
        console.print(
            f"[bold]Vanna scenarios[/bold]  net VEX {_money(v.net_vex)}/vol pt\n"
            f"  IV −1 pt → {_money(v.flow_at(-1.0))}   "
            f"IV −2 pts → {_money(v.flow_at(-2.0))}   "
            f"IV +5 pts → {_money(v.flow_at(5.0))}"
        )

    if result.term.slope is not None:
        console.print(
            f"[bold]Term structure[/bold]  {result.term.shape} "
            f"({result.term.slope:+.2f} vol pts front-to-second)"
            + (f", VIX {result.term.vix_spot:.2f}" if result.term.vix_spot else "")
        )

    console.print("\n[bold]Signals[/bold]")
    for signal in regime.signals:
        colour = {"supportive": "green", "pressuring": "red"}.get(signal.direction, "yellow")
        console.print(f"  [{colour}]●[/{colour}] [bold]{signal.name}[/bold]: {signal.detail}")

    if regime.notes:
        console.print()
        for note in regime.notes:
            console.print(f"  [yellow]![/yellow] [dim]{note}[/dim]")

    excluded = result.report.excluded
    console.print(
        f"\n[dim]rows: {excluded.get('input_rows', 0):,} fetched → "
        f"{excluded.get('rows_used', 0):,} used "
        f"(−{excluded.get('dropped_dte_or_strike_window', 0):,} outside window, "
        f"−{excluded.get('dropped_no_open_interest', 0):,} no OI, "
        f"−{excluded.get('dropped_no_iv', 0):,} no IV)[/dim]"
    )


# --------------------------------------------------------------------------- snapshot
@app.command()
def snapshot(
    symbols: Optional[List[str]] = typer.Argument(
        None, help="Tickers to fetch. Defaults to the configured watchlist."
    ),
    provider: Optional[str] = typer.Option(None, "--provider", "-p", help="Force one provider."),
) -> None:
    """Fetch and store chains without running analytics. The cheapest way to build history."""
    from .analysis import fetch_snapshot
    from .store import SnapshotStore

    try:
        settings = _settings()
        settings.ensure_directories()
        store = SnapshotStore(settings.store_path, parquet_dir=settings.parquet_dir)
        targets = [s.upper() for s in (symbols or settings.watchlist)]

        table = Table(header_style="dim")
        table.add_column("Symbol")
        table.add_column("Source")
        table.add_column("Spot", justify="right")
        table.add_column("Contracts", justify="right")
        table.add_column("Snapshot id", justify="right")

        for symbol in targets:
            try:
                snap = fetch_snapshot(symbol, settings, provider=provider)
                snapshot_id = store.save_snapshot(snap)
                table.add_row(
                    symbol,
                    snap.source,
                    f"{snap.spot:,.2f}",
                    f"{len(snap.contracts):,}",
                    str(snapshot_id),
                )
            except DealerflowError as exc:
                table.add_row(symbol, "[red]failed[/red]", "—", "—", f"[red]{exc}[/red]")
        console.print(table)
    except DealerflowError as exc:
        _fail(exc)


# --------------------------------------------------------------------------- levels
@app.command()
def levels(
    symbol: str = typer.Argument(..., help="Underlying ticker."),
    provider: Optional[str] = typer.Option(None, "--provider", "-p"),
) -> None:
    """Print just the structural levels. Fast, terse — good for a morning glance."""
    from .analysis import analyze as run_analysis

    try:
        settings = _settings()
        result = run_analysis(symbol, settings, provider=provider, persist=False)
    except DealerflowError as exc:
        _fail(exc)
        return

    lv = result.levels
    console.print(
        f"\n[bold]{result.underlying}[/bold] {result.spot:,.2f}  "
        f"[dim]{result.as_of:%Y-%m-%d %H:%M} UTC[/dim]"
    )
    for name, value in (
        ("zero gamma", lv.zero_gamma),
        ("call wall", lv.call_wall),
        ("put wall", lv.put_wall),
        ("vanna flip", lv.vanna_flip),
        ("max pain", lv.max_pain),
        ("front magnet", lv.magnet),
    ):
        distance = lv.distance_pct(value)
        if value is None:
            console.print(f"  {name:14} —")
        else:
            console.print(f"  {name:14} {value:>10,.2f}   [dim]{distance:+.2f}%[/dim]")
    console.print(
        f"\n  spot is [bold]{'above' if lv.above_zero_gamma else 'below'}[/bold] zero gamma → "
        f"{'long' if lv.above_zero_gamma else 'short'}-gamma regime"
        if lv.above_zero_gamma is not None
        else "\n  [dim]net gamma does not change sign within the search window[/dim]"
    )


# --------------------------------------------------------------------------- charm
@app.command("charm-decay")
def charm_decay(
    symbol: str = typer.Argument(..., help="Underlying ticker."),
    days: int = typer.Option(10, "--days", "-d", help="Calendar days to project."),
    provider: Optional[str] = typer.Option(None, "--provider", "-p"),
    chart: bool = typer.Option(True, "--chart/--no-chart", help="Also render the chart."),
) -> None:
    """Project the day-by-day mechanical dealer flow from time decay alone."""
    from .analysis import analyze as run_analysis

    try:
        settings = _settings()
        result = run_analysis(
            symbol, settings, provider=provider, persist=False, charm_horizon_days=days
        )
    except DealerflowError as exc:
        _fail(exc)
        return

    charm = result.charm
    if charm is None:
        _fail(RuntimeError("charm projection unavailable"))
        return

    table = Table(
        title=f"{result.underlying} — projected charm flow (spot {result.spot:,.2f} and IV fixed)",
        title_justify="left",
        header_style="dim",
    )
    table.add_column("Date")
    table.add_column("Session", justify="center")
    table.add_column("Charm flow", justify="right")
    table.add_column("Cumulative", justify="right")
    table.add_column("Settlement runoff", justify="right", style="dim")
    table.add_column("Live", justify="right", style="dim")

    for row in charm.frame.to_dict("records"):
        colour = "green" if row["daily_flow"] >= 0 else "red"
        table.add_row(
            str(row["date"]),
            "•" if row["is_trading_day"] else "[dim]—[/dim]",
            f"[{colour}]{_money(row['daily_flow'])}[/{colour}]",
            _money(row["cumulative_flow"]),
            _money(row.get("settlement_delta_runoff")),
            f"{row['contracts_live']:,}",
        )
    console.print(table)

    summary = charm.summary()
    console.print(
        f"Total mechanical dealer [bold]{summary['direction']}[/bold]: "
        f"{_money(charm.total_flow)} over {days} calendar days "
        f"({summary['total_flow_pct_of_delta']}% of the book's gross delta).\n"
        f"[dim]Settlement runoff is delta leaving the book at expiration — a settlement "
        f"mechanic, not charm decay. It is excluded from the charm totals.[/dim]"
    )

    if chart:
        from .charts import plot_charm_decay

        path = plot_charm_decay(
            result,
            out_dir=settings.output.directory,
            theme=settings.output.chart_style,
            dpi=settings.output.chart_dpi,
        )
        if path:
            console.print(f"\n[dim]chart →[/dim] {path}")


# --------------------------------------------------------------------------- vanna
@app.command("vanna-scenarios")
def vanna_scenarios_cmd(
    symbol: str = typer.Argument(..., help="Underlying ticker."),
    provider: Optional[str] = typer.Option(None, "--provider", "-p"),
    adv: Optional[float] = typer.Option(
        None, "--adv", help="Dollar average daily volume, to express flows as a % of ADV."
    ),
    chart: bool = typer.Option(True, "--chart/--no-chart"),
) -> None:
    """Show dealer hedging flow across a ladder of implied-volatility shocks."""
    from .analysis import analyze_snapshot, fetch_snapshot
    from .flows import vanna_scenarios as build_scenarios

    try:
        settings = _settings()
        snap = fetch_snapshot(symbol, settings, provider=provider)
        result = analyze_snapshot(snap, settings, include_charm=False)
        scenarios = build_scenarios(snap, result.report, average_daily_volume_usd=adv)
    except DealerflowError as exc:
        _fail(exc)
        return

    table = Table(
        title=f"{result.underlying} — dealer hedge flow vs. parallel IV shift "
        f"(net VEX {_money(scenarios.net_vex)}/vol pt)",
        title_justify="left",
        header_style="dim",
    )
    table.add_column("IV shift", justify="right")
    table.add_column("Dealer flow (repriced)", justify="right")
    table.add_column("Linear estimate", justify="right", style="dim")
    table.add_column("Direction")
    if adv:
        table.add_column("% of ADV", justify="right")

    for row in scenarios.frame.to_dict("records"):
        colour = "green" if row["hedge_flow"] >= 0 else "red"
        cells = [
            f"{row['iv_shift_points']:+.1f} pts",
            f"[{colour}]{_money(row['hedge_flow'])}[/{colour}]",
            _money(row["linear_estimate"]),
            row["direction"],
        ]
        if adv:
            cells.append(f"{row.get('flow_pct_of_adv', 0):+.1f}%")
        table.add_row(*cells)
    console.print(table)
    console.print(
        "[dim]Repriced values recompute every contract's delta at the shifted IV; the linear "
        "estimate is −VEX × Δσ. Divergence between them is vanna's non-linearity.[/dim]"
    )

    if chart:
        from .charts import plot_vanna_scenarios

        path = plot_vanna_scenarios(
            result,
            out_dir=settings.output.directory,
            theme=settings.output.chart_style,
            dpi=settings.output.chart_dpi,
        )
        if path:
            console.print(f"\n[dim]chart →[/dim] {path}")


# --------------------------------------------------------------------------- strategy
@app.command()
def strategy(
    symbol: str = typer.Argument(..., help="Underlying ticker, e.g. SPX, SPY, QQQ."),
    provider: Optional[str] = typer.Option(None, "--provider", "-p"),
    dte: int = typer.Option(30, "--dte", help="Target days to expiry for the primary expiry."),
    width: float = typer.Option(
        2.0, "--width", help="Wing width as a percent of spot (2.0 == 2%)."
    ),
    top: int = typer.Option(4, "--top", "-n", help="Maximum candidates to show."),
    min_oi: float = typer.Option(100.0, "--min-oi", help="Minimum open interest per leg."),
    charts: bool = typer.Option(True, "--charts/--no-charts", help="Render payoff diagrams."),
    json_out: bool = typer.Option(False, "--json", help="Emit candidates as JSON."),
) -> None:
    """Propose option structures consistent with the dealer-flow read.

    Candidate expressions only — NOT advice, and deliberately no position sizing. Each candidate
    reports capital at risk per structure so you can size it yourself.
    """
    from .analysis import analyze as run_analysis
    from .strategy import DISCLAIMER, StrategyConfig, recommend_strategies

    try:
        settings = _settings()
        settings.ensure_directories()

        config = StrategyConfig(
            target_dte=dte,
            wing_width_pct=width / 100.0,
            min_open_interest=min_oi,
        )

        # Calendars need a back month well beyond the front expiry, so the exposure engine's DTE
        # filter has to reach further than `analyze` would use by default. Widening here (rather
        # than making the user discover it) is why a calendar can appear at all.
        required = config.required_chain_days()
        if settings.market.max_dte is not None and settings.market.max_dte < required:
            log.info(
                "widening max_dte from %d to %d so a calendar back month is available",
                settings.market.max_dte,
                required,
            )
            settings.market.max_dte = required

        result = run_analysis(symbol, settings, provider=provider, persist=False)
        candidates = recommend_strategies(result, config=config, max_candidates=top)
    except DealerflowError as exc:
        _fail(exc, "try a different --dte, or --min-oi 0 on a thin chain")
        return

    if json_out:
        typer.echo(
            json.dumps(
                {
                    "underlying": result.underlying,
                    "spot": result.spot,
                    "as_of": result.as_of.isoformat(),
                    "regime": result.regime.summary(),
                    "config": config.describe(),
                    "disclaimer": DISCLAIMER,
                    "candidates": [c.summary() for c in candidates],
                },
                indent=2,
                default=str,
            )
        )
        return

    console.print()
    console.print(
        Panel(
            f"[bold]{result.underlying}[/bold]  {result.spot:,.2f}\n"
            f"[bold cyan]{result.regime.regime.replace('_', ' ')}[/bold cyan] — flow bias "
            f"[bold]{result.regime.bias}[/bold], conviction {result.regime.conviction:.0%}\n\n"
            f"{result.regime.cycle.narrative()}",
            title="the read these expressions are built on",
            border_style="cyan",
        )
    )

    if not candidates:
        console.print(
            "\n[yellow]No candidate structures.[/yellow] Either no archetype's flow conditions "
            "were met, or the chain had no liquid strikes to build one.\n"
            "[dim]That is a legitimate answer — a forced suggestion would be worse. Try "
            "--min-oi 0, a different --dte, or check 'dealerflow analyze' for the regime.[/dim]"
        )
        return

    for rank, candidate in enumerate(candidates, start=1):
        _print_candidate(rank, candidate, result)

    console.print()
    console.print(
        Panel(
            DISCLAIMER,
            title="[bold red]read this[/bold red]",
            border_style="red",
        )
    )

    if charts and settings.output.write_charts:
        from .charts import plot_strategy_payoff

        console.print(f"\n[dim]payoff diagrams →[/dim] {settings.output.directory}")
        for candidate in candidates:
            path = plot_strategy_payoff(
                candidate,
                result,
                out_dir=settings.output.directory,
                theme=settings.output.chart_style,
                dpi=settings.output.chart_dpi,
            )
            if path:
                console.print(f"  [dim]{candidate.archetype:22}[/dim] {path.name}")


def _print_candidate(rank: int, candidate: Any, result: Any) -> None:
    """Render one candidate structure to the console."""
    direction_colour = {
        "bullish": "green",
        "bearish": "red",
        "neutral": "cyan",
        "long_vol": "magenta",
    }.get(candidate.direction, "white")

    console.print(
        f"\n[bold]{rank}. {candidate.name}[/bold]  "
        f"[{direction_colour}]{candidate.direction}[/{direction_colour}]  "
        f"[dim]alignment {candidate.alignment:.0%}[/dim]"
    )

    legs = Table(show_header=True, header_style="dim", box=None, padding=(0, 2))
    legs.add_column("")
    legs.add_column("Contract")
    legs.add_column("Mid", justify="right")
    legs.add_column("Bid/Ask", justify="right", style="dim")
    legs.add_column("IV", justify="right")
    legs.add_column("Δ", justify="right")
    legs.add_column("OI", justify="right", style="dim")
    for leg in candidate.legs:
        colour = "green" if leg.action == "buy" else "red"
        legs.add_row(
            f"[{colour}]{leg.action.upper()}[/{colour}]",
            f"{leg.expiry:%b %d} {leg.strike:,.0f}{leg.opt_type}",
            f"{leg.price:,.2f}",
            f"{leg.bid:,.2f}/{leg.ask:,.2f}",
            f"{leg.iv * 100:.1f}%",
            f"{leg.delta:+.3f}",
            f"{leg.open_interest:,.0f}",
        )
    console.print(legs)

    max_profit = (
        "[yellow]unbounded[/yellow]"
        if candidate.max_profit is None
        else f"${candidate.max_profit:,.0f}"
    )
    max_loss = (
        "[bold red]UNBOUNDED[/bold red]"
        if candidate.max_loss is None
        else f"${candidate.max_loss:,.0f}"
    )
    flow = "credit" if candidate.is_credit else "debit"
    amount = candidate.credit_received if candidate.is_credit else candidate.debit_paid
    parts = [
        f"net [bold]{flow} ${abs(amount):,.0f}[/bold]",
        f"max profit {max_profit}",
        f"max loss {max_loss}",
        f"[bold]capital at risk ${candidate.capital_at_risk:,.0f}[/bold] per structure",
    ]
    if candidate.risk_reward is not None:
        parts.append(f"R:R {candidate.risk_reward:.2f}")
    if candidate.probability_otm is not None:
        parts.append(f"~{candidate.probability_otm:.0%} OTM at expiry")
    console.print("   " + "  ·  ".join(parts))

    if candidate.breakevens:
        console.print(
            "   breakeven"
            + ("s " if len(candidate.breakevens) > 1 else " ")
            + ", ".join(f"{b:,.0f}" for b in candidate.breakevens)
            + (
                f"  [dim]({', '.join(f'{(b / result.spot - 1) * 100:+.1f}%' for b in candidate.breakevens)})[/dim]"
            )
        )

    g = candidate.structure_greeks
    console.print(
        f"   [dim]delta[/dim] {g['delta_shares']:+,.0f} sh  "
        f"[dim]gamma[/dim] {g['gamma_shares_per_pct']:+,.1f} sh/1%  "
        f"[dim]vega[/dim] ${g['vega_per_vol_pt']:+,.0f}/vol pt  "
        f"[dim]theta[/dim] ${g['theta_per_day']:+,.0f}/day  "
        f"[dim]charm[/dim] {g['charm_shares_per_day']:+,.1f} sh/day"
    )
    if candidate.spread_cost_pct is not None:
        console.print(
            f"   [dim]widest leg bid/ask is {candidate.spread_cost_pct:.0%} of the structure "
            f"price — fill risk, not free money[/dim]"
        )

    console.print(f"\n   [bold]Thesis[/bold]  {candidate.thesis}")
    if candidate.supports:
        console.print("   [bold green]Supported by[/bold green]")
        for line in candidate.supports:
            console.print(f"     [green]+[/green] {line}")
    if candidate.risks:
        console.print("   [bold red]Risks[/bold red]")
        for line in candidate.risks:
            console.print(f"     [red]-[/red] {line}")
    if candidate.invalidation:
        console.print("   [bold yellow]Thesis is void if[/bold yellow]")
        for line in candidate.invalidation:
            console.print(f"     [yellow]![/yellow] {line}")
    if candidate.management:
        console.print("   [bold]Timing[/bold]")
        for line in candidate.management:
            console.print(f"     • {line}")
    for note in candidate.notes:
        console.print(f"   [dim]note: {note}[/dim]")


# --------------------------------------------------------------------------- calendar
@app.command()
def calendar(
    months: int = typer.Option(3, "--months", "-m", help="Months of calendar to print."),
    start: Optional[str] = typer.Option(
        None, "--start", help="Start date YYYY-MM-DD (default: today)."
    ),
) -> None:
    """Print the VIX / SPX expiration calendar and today's cycle position."""
    from .expirations import cycle_context, expiration_calendar

    try:
        reference = dt.date.fromisoformat(start) if start else dt.date.today()
    except ValueError as exc:
        _fail(exc, "use YYYY-MM-DD")
        return

    ctx = cycle_context(reference)
    console.print(
        Panel(
            f"[bold]{reference:%A %d %B %Y}[/bold]\n"
            f"phase: [bold cyan]{ctx.phase}[/bold cyan]"
            + ("  [red](flow vacuum)[/red]" if ctx.in_flow_vacuum else "")
            + f"\n\n{ctx.narrative()}",
            title="cycle position",
            border_style="cyan",
        )
    )

    end = reference + dt.timedelta(days=31 * months)
    table = Table(header_style="dim")
    table.add_column("Date")
    table.add_column("Day")
    table.add_column("Event")
    table.add_column("In", justify="right")
    for event in expiration_calendar(reference, end):
        days = event.days_from(reference)
        style = "bold" if days <= 7 else ""
        table.add_row(
            f"[{style}]{event.date:%Y-%m-%d}[/{style}]" if style else f"{event.date:%Y-%m-%d}",
            event.date.strftime("%a"),
            event.label,
            f"{days}d" if days else "today",
        )
    console.print(table)


# --------------------------------------------------------------------------- watch
@app.command()
def watch(
    symbols: Optional[List[str]] = typer.Argument(
        None, help="Tickers to monitor. Defaults to the configured watchlist."
    ),
    interval: Optional[int] = typer.Option(
        None, "--interval", "-i", help="Minutes between snapshots (overrides config)."
    ),
    once: bool = typer.Option(False, "--once", help="Run a single pass and exit (for cron)."),
    force: bool = typer.Option(
        False, "--force", help="Ignore the market-hours check (useful for testing)."
    ),
    charts: bool = typer.Option(True, "--charts/--no-charts"),
) -> None:
    """Run the monitoring loop: scheduled snapshots, alerts, and charts."""
    from .watch import run_watch

    try:
        settings = _settings()
        if interval is not None:
            settings.watch.interval_minutes = interval
        settings.output.write_charts = charts
        console.print(
            f"[bold cyan]dealerflow watch[/bold cyan] — "
            f"{', '.join(s.upper() for s in (symbols or settings.watchlist))} "
            f"every {settings.watch.interval_minutes} min. Ctrl-C to stop."
        )
        run_watch(settings, symbols=symbols, once=once, force=force)
    except KeyboardInterrupt:
        console.print("\n[dim]stopped[/dim]")
    except DealerflowError as exc:
        _fail(exc)


# --------------------------------------------------------------------------- report
@app.command()
def report(
    symbol: str = typer.Argument(..., help="Underlying ticker."),
    fmt: str = typer.Option("html", "--format", "-f", help="markdown, json, or html."),
    provider: Optional[str] = typer.Option(None, "--provider", "-p"),
    charts: bool = typer.Option(True, "--charts/--no-charts", help="Embed charts (html only)."),
) -> None:
    """Write a full report (Markdown, JSON, or self-contained HTML with charts embedded)."""
    from .analysis import analyze as run_analysis
    from .report import write_report

    try:
        settings = _settings()
        settings.ensure_directories()
        result = run_analysis(symbol, settings, provider=provider)

        chart_paths: List[Path] = []
        if charts and fmt.lower() == "html":
            from .charts import render_all

            chart_paths = list(
                render_all(
                    result,
                    out_dir=settings.output.directory,
                    theme=settings.output.chart_style,
                    dpi=settings.output.chart_dpi,
                ).values()
            )

        path = write_report(result, settings.output.directory, fmt=fmt, chart_paths=chart_paths)
    except (DealerflowError, ValueError) as exc:
        _fail(exc)
        return
    console.print(f"[green]✓[/green] {path}")


# --------------------------------------------------------------------------- history
@app.command()
def history(
    symbol: str = typer.Argument(..., help="Underlying ticker."),
    limit: int = typer.Option(30, "--limit", "-n", help="Number of snapshots to show."),
    chart: bool = typer.Option(False, "--chart", help="Render the level-history chart."),
) -> None:
    """Show stored metric history — how exposures and levels have migrated over time."""
    from .store import SnapshotStore

    try:
        settings = _settings()
        store = SnapshotStore(settings.store_path, parquet_dir=settings.parquet_dir)
        frame = store.metric_history(
            symbol,
            ["spot", "net_gex", "net_vex", "zero_gamma", "call_wall", "put_wall", "regime"],
            limit=limit,
        )
    except DealerflowError as exc:
        _fail(exc)
        return

    if frame.empty:
        console.print(
            f"[yellow]no stored history for {symbol.upper()}[/yellow]\n"
            "[dim]run 'dealerflow snapshot' or 'dealerflow watch' first[/dim]"
        )
        return

    table = Table(header_style="dim")
    table.add_column("As of (UTC)")
    table.add_column("Spot", justify="right")
    table.add_column("Net GEX", justify="right")
    table.add_column("Net VEX", justify="right")
    table.add_column("Zero gamma", justify="right")
    table.add_column("Regime")

    def num(source: Dict[str, Any], key: str) -> Optional[float]:
        """Coerce a metric cell to float, tolerating text values and gaps."""
        try:
            return float(source.get(key))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None

    for raw in frame.tail(limit).to_dict("records"):
        row: Dict[str, Any] = {str(k): v for k, v in raw.items()}
        spot = num(row, "spot")
        zg = num(row, "zero_gamma")
        table.add_row(
            str(row.get("as_of", ""))[:16],
            f"{spot:,.2f}" if spot else "—",
            _money(num(row, "net_gex")),
            _money(num(row, "net_vex")),
            f"{zg:,.0f}" if zg else "—",
            str(row.get("regime", "—")),
        )
    console.print(table)

    if chart:
        from .charts import plot_level_history

        path = plot_level_history(
            frame,
            symbol.upper(),
            out_dir=settings.output.directory,
            theme=settings.output.chart_style,
            dpi=settings.output.chart_dpi,
        )
        if path:
            console.print(f"\n[dim]chart →[/dim] {path}")


# --------------------------------------------------------------------------- oi-change
@app.command("oi-change")
def oi_change(
    symbol: str = typer.Argument(..., help="Underlying ticker."),
    top: int = typer.Option(20, "--top", "-n", help="Rows to show."),
) -> None:
    """Day-over-day open-interest change by strike — what customers actually added."""
    from .store import SnapshotStore

    try:
        settings = _settings()
        store = SnapshotStore(settings.store_path, parquet_dir=settings.parquet_dir)
        frame = store.open_interest_change(symbol)
    except DealerflowError as exc:
        _fail(exc)
        return

    if frame.empty:
        console.print(
            f"[yellow]need snapshots from two different sessions for {symbol.upper()}[/yellow]\n"
            "[dim]open interest is published once daily, so run this after a second day of "
            "collection[/dim]"
        )
        return

    table = Table(
        title=f"{symbol.upper()} open-interest change "
        f"({frame['prior_trade_date'].iloc[0]} → {frame['trade_date'].iloc[0]})",
        title_justify="left",
        header_style="dim",
    )
    table.add_column("Expiry")
    table.add_column("Strike", justify="right")
    table.add_column("Type", justify="center")
    table.add_column("OI now", justify="right")
    table.add_column("OI prior", justify="right")
    table.add_column("Change", justify="right")

    for row in frame.head(top).to_dict("records"):
        change = row["oi_change"]
        colour = "green" if change > 0 else "red"
        table.add_row(
            str(row["expiry"]),
            f"{row['strike']:,.0f}",
            row["opt_type"],
            f"{row['open_interest_now']:,.0f}",
            f"{row['open_interest_prior']:,.0f}",
            f"[{colour}]{change:+,.0f}[/{colour}]",
        )
    console.print(table)


# --------------------------------------------------------------------------- store
@app.command("store-info")
def store_info() -> None:
    """Show what is in the snapshot store."""
    from .store import SnapshotStore

    try:
        settings = _settings()
        stats = SnapshotStore(settings.store_path, parquet_dir=settings.parquet_dir).stats()
    except DealerflowError as exc:
        _fail(exc)
        return

    console.print(
        Panel(
            f"path       {stats['path']}\n"
            f"size       {stats['size_mb']} MB\n"
            f"snapshots  {stats['snapshots']:,}\n"
            f"contracts  {stats['contract_rows']:,}\n"
            f"alerts     {stats['alerts']:,}\n"
            f"range      {stats['earliest'] or '—'}  →  {stats['latest'] or '—'}",
            title="snapshot store",
            border_style="cyan",
        )
    )
    if stats["by_symbol"]:
        table = Table(header_style="dim")
        table.add_column("Symbol")
        table.add_column("Source")
        table.add_column("Snapshots", justify="right")
        for row in stats["by_symbol"]:
            table.add_row(row["underlying"], row["source"], f"{row['snapshots']:,}")
        console.print(table)


@app.command()
def prune(
    days: Optional[int] = typer.Option(
        None, "--days", help="Delete snapshots older than this (default: config value)."
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt."),
) -> None:
    """Delete old snapshots and reclaim disk space."""
    from .store import SnapshotStore

    try:
        settings = _settings()
        retain = days if days is not None else settings.retain_snapshot_days
        if not yes:
            typer.confirm(
                f"Delete all snapshots older than {retain} days from {settings.store_path}?",
                abort=True,
            )
        removed = SnapshotStore(settings.store_path).prune(retain)
    except DealerflowError as exc:
        _fail(exc)
        return
    console.print(f"[green]✓[/green] removed {removed} snapshot(s)")


# --------------------------------------------------------------------------- config
@app.command("show-config")
def show_config() -> None:
    """Print the effective configuration after merging YAML, environment, and defaults."""
    try:
        settings = _settings()
    except DealerflowError as exc:
        _fail(exc)
        return

    payload = json.loads(settings.model_dump_json())
    for secret in (
        "tradier_token",
        "polygon_key",
        "smtp_password",
        "discord_webhook_url",
        "slack_webhook_url",
    ):
        if payload.get(secret):
            payload[secret] = "***set***"
    typer.echo(json.dumps(payload, indent=2, default=str))


@app.command("check-rules")
def check_rules() -> None:
    """Validate the alert rules file without running anything."""
    from .alerts import load_rules

    try:
        settings = _settings()
        rules = load_rules(settings.alerts_file)
    except DealerflowError as exc:
        _fail(exc, "check the YAML indentation and the 'kind' spelling")
        return

    if not rules:
        console.print(
            f"[yellow]no rules loaded[/yellow] [dim]({settings.alerts_file})[/dim]\n"
            "[dim]copy alerts.example.yaml to alerts.yaml to enable alerting[/dim]"
        )
        return

    table = Table(header_style="dim")
    table.add_column("Rule")
    table.add_column("Kind")
    table.add_column("Severity")
    table.add_column("Symbols")
    table.add_column("Cooldown", justify="right")
    for rule in rules:
        table.add_row(
            rule.name,
            rule.kind,
            rule.severity,
            ", ".join(rule.symbols) if rule.symbols else "all",
            f"{rule.cooldown_minutes}m",
        )
    console.print(table)
    console.print(f"[green]✓[/green] {len(rules)} rule(s) valid")


@app.command()
def serve(
    host: str = typer.Option(
        "127.0.0.1", "--host", help="Bind address. Use 0.0.0.0 in a container."
    ),
    port: int = typer.Option(8765, "--port", "-p", help="Port to listen on."),
    reload: bool = typer.Option(
        False, "--reload", help="Auto-reload on code changes (development)."
    ),
    open_browser: bool = typer.Option(
        False, "--open", help="Open a browser once the server is up."
    ),
) -> None:
    """Run the interactive web application.

    Reads from the snapshot store rather than fetching per page load, so run ``dealerflow watch``
    alongside it (or use the in-app Refresh button) to keep the data current.

    Without a configured password the app runs in OPEN MODE and refuses to bind to anything but
    loopback. Set one with ``dealerflow hash-password`` before exposing it.
    """
    try:
        import uvicorn
    except ImportError:
        _fail(
            RuntimeError("the web extra is not installed"),
            "pip install 'dealerflow[web]'",
        )
        return

    from .web.app import build_app
    from .web.vendor import assets_present, vendor_assets

    try:
        settings = _settings()
        settings.ensure_directories()

        # The UI cannot draw a chart without its vendored libraries. Fetching them on first run
        # is friendlier than failing with a blank page, and it only ever happens once.
        if not assets_present():
            console.print("[dim]first run: downloading front-end assets…[/dim]")
            try:
                vendor_assets()
            except DealerflowError as exc:
                console.print(f"[yellow]warning:[/yellow] {exc}")
                console.print("[dim]the app will start, but charts will be unavailable[/dim]")

        application = build_app(settings, host=host)
    except DealerflowError as exc:
        _fail(exc)
        return

    url = f"http://{'localhost' if host in ('0.0.0.0', '127.0.0.1') else host}:{port}"
    console.print(f"\n[bold cyan]dealerflow[/bold cyan] → {url}")
    if application.state.open_mode:
        console.print("[yellow]open mode — no password set. Do not expose this port.[/yellow]")
    console.print("[dim]Ctrl-C to stop[/dim]\n")

    if open_browser:
        import threading
        import webbrowser

        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    if reload:
        # Reload needs an import string rather than an instance, so config comes from the
        # environment in that mode.
        uvicorn.run(
            "dealerflow.web.app:create_app",
            factory=True,
            host=host,
            port=port,
            reload=True,
            log_level="warning",
        )
    else:
        uvicorn.run(application, host=host, port=port, log_level="warning")


@app.command("hash-password")
def hash_password_cmd(
    password: Optional[str] = typer.Option(
        None,
        "--password",
        help="Password to hash. Omit to be prompted (which keeps it out of your shell history).",
    ),
) -> None:
    """Generate a password hash for the web application.

    Put the output in ``DEALERFLOW_WEB__PASSWORD_HASH`` (preferred) or ``web.password_hash`` in
    config.yaml. The plaintext is never stored anywhere.
    """
    from .web.security import hash_password

    if password is None:
        password = typer.prompt("Password", hide_input=True, confirmation_prompt=True)
    if len(password) < 8:
        _fail(ValueError("use at least 8 characters"))
        return

    digest = hash_password(password)
    console.print("\n[bold]Password hash generated.[/bold] Add it to your environment:\n")
    console.print(f"  [cyan]DEALERFLOW_WEB__PASSWORD_HASH[/cyan]='{digest}'\n")
    console.print(
        "[dim]Also set DEALERFLOW_WEB__SECRET_KEY to a long random string so sessions survive "
        "restarts:[/dim]"
    )
    console.print(f"  [cyan]DEALERFLOW_WEB__SECRET_KEY[/cyan]='{_random_secret()}'\n")


@app.command("vendor-assets")
def vendor_assets_cmd(
    force: bool = typer.Option(False, "--force", help="Re-download even if files exist."),
) -> None:
    """Download the web UI's JavaScript libraries so they are served from your own origin.

    Keeps the content security policy strict (no remote script origins) and lets the UI work
    offline. Run once after install; the Docker image does this at build time.
    """
    from .web.vendor import ASSETS, vendor_assets

    try:
        written = vendor_assets(force=force)
    except DealerflowError as exc:
        _fail(exc)
        return

    if not written:
        console.print("[green]✓[/green] assets already vendored (use --force to re-download)")
        return
    for path in written:
        console.print(f"  [green]✓[/green] {path.name}")
    console.print(f"\n[dim]{len(ASSETS)} asset(s) in {written[0].parent}[/dim]")


def _random_secret() -> str:
    import secrets

    return secrets.token_urlsafe(48)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(app())
