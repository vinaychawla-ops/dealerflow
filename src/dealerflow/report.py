"""Report generation: Markdown, JSON, and a self-contained HTML page.

Reports exist so a run can be read later, or by someone else, without rerunning anything.
They embed the assumptions and the exclusion diagnostics alongside the numbers — a dealer
exposure figure without its sign convention and its dropped-row count is not interpretable.

Formats
-------
``markdown``  Portable, diff-friendly, pastes into a journal or an issue.
``json``      The full :meth:`AnalysisResult.summary` payload for downstream tooling.
``html``      Markdown plus embedded charts as base64 — one file, no assets directory,
              opens anywhere. Useful for emailing a daily read to yourself.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .analysis import AnalysisResult
from .logging_setup import get_logger

__all__ = ["render_html", "render_json", "render_markdown", "write_report"]

log = get_logger(__name__)


def _money(value: Optional[float], *, unit: str = "bn") -> str:
    if value is None:
        return "n/a"
    divisor = 1e9 if unit == "bn" else 1e6
    return f"${value / divisor:+,.2f}{unit}"


def _level_line(name: str, entry: Optional[Dict[str, Any]]) -> str:
    if not entry:
        return f"| {name} | — | — |"
    return f"| {name} | {entry['level']:,.2f} | {entry['distance_pct']:+.2f}% |"


def render_markdown(result: AnalysisResult, *, include_tables: bool = True) -> str:
    """Full Markdown report for one analysis."""
    summary = result.summary()
    exposures = summary["exposures"]
    levels = summary["levels"]
    cycle = summary["cycle"]
    term = summary["term_structure"]

    lines: List[str] = [
        f"# {result.underlying} dealer-flow report",
        "",
        f"**Spot** {result.spot:,.2f} &nbsp;|&nbsp; "
        f"**As of** {result.as_of:%Y-%m-%d %H:%M} UTC &nbsp;|&nbsp; "
        f"**Source** `{result.snapshot.source}` &nbsp;|&nbsp; "
        f"**Contracts used** {exposures['contracts_used']:,}",
        "",
        "## Read",
        "",
        f"**{result.regime.regime.replace('_', ' ').title()}** — flow bias "
        f"*{result.regime.bias}*, conviction {result.regime.conviction:.0%}.",
        "",
        result.regime.cycle.narrative(),
        "",
        "### Signals",
        "",
    ]
    for signal in result.regime.signals:
        lines.append(
            f"- **{signal.name}** ({signal.direction}, strength {signal.strength:.2f}) — {signal.detail}"
        )

    lines += [
        "",
        "## Net dealer exposures",
        "",
        "| Metric | Net | Gross | Unit |",
        "| --- | --- | --- | --- |",
        f"| DEX | {_money(exposures['totals']['dex'])} | {_money(exposures['gross']['dex'])} | $ of dealer delta |",
        f"| GEX | {_money(exposures['totals']['gex'])} | {_money(exposures['gross']['gex'])} | per 1% move in spot |",
        f"| VEX | {_money(exposures['totals']['vex'])} | {_money(exposures['gross']['vex'])} | per 1 vol point of IV |",
        f"| CHEX | {_money(exposures['totals']['chex'])} | {_money(exposures['gross']['chex'])} | per calendar day |",
        "",
        f"Gamma balance **{exposures['gamma_balance']:+.2f}**, "
        f"vanna balance **{exposures['vanna_balance']:+.2f}** (net / gross, range −1 to +1).",
        "",
        "## Structural levels",
        "",
        "| Level | Price | Distance |",
        "| --- | --- | --- |",
        _level_line("Spot", {"level": levels["spot"], "distance_pct": 0.0}),
        _level_line("Zero gamma", levels["zero_gamma"]),
        _level_line("Call wall", levels["call_wall"]),
        _level_line("Put wall", levels["put_wall"]),
        _level_line("Vanna flip", levels["vanna_flip"]),
        _level_line("Max pain", levels["max_pain"]),
        _level_line("Front-expiry magnet", levels["magnet"]),
        "",
        "## Expiration cycle",
        "",
        f"- Phase: **{cycle['phase']}**" + ("  ← flow vacuum" if cycle["in_flow_vacuum"] else ""),
        f"- Next VIX expiration: **{cycle['next_vix_expiration']['date']}** "
        f"({cycle['next_vix_expiration']['weekday']}, {cycle['days_to_vix_expiration']} calendar days)",
        f"- Next SPX OpEx: **{cycle['next_spx_opex']['date']}** "
        f"({cycle['next_spx_opex']['weekday']}, {cycle['days_to_opex']} calendar days)",
        f"- Previous OpEx: {cycle['previous_spx_opex']['date']} ({cycle['days_since_opex']} days ago)",
        "",
        "## Implied volatility term structure",
        "",
        f"Shape **{term['shape']}**, slope **{term['slope_vol_points']} vol points** front-to-second."
        + (f" VIX index {term['vix_spot']:.2f}." if term.get("vix_spot") else ""),
        "",
    ]

    if term.get("points"):
        lines += ["| Expiry | DTE | ATM IV |", "| --- | --- | --- |"]
        lines += [
            f"| {p['expiry']} | {p['dte']} | {p['atm_iv_pct']:.2f}% |" for p in term["points"][:8]
        ]
        lines.append("")

    if result.charm is not None and include_tables:
        charm = result.charm
        lines += [
            "## Projected charm flow (time decay only, spot and IV held fixed)",
            "",
            f"Cumulative **{_money(charm.total_flow)}** of dealer "
            f"{'buying' if charm.total_flow > 0 else 'selling'} over {charm.horizon_days} calendar days "
            f"({charm.summary()['total_flow_pct_of_delta']}% of the book's gross delta).",
            "",
            "| Date | Session | Charm flow | Cumulative | Settlement runoff | Live contracts |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for row in charm.frame.to_dict("records"):
            lines.append(
                f"| {row['date']} | {'yes' if row['is_trading_day'] else 'no'} "
                f"| {_money(row['daily_flow'])} | {_money(row['cumulative_flow'])} "
                f"| {_money(row.get('settlement_delta_runoff'))} | {row['contracts_live']:,} |"
            )
        lines.append("")

    if result.vanna is not None and include_tables:
        lines += [
            "## Vanna scenarios (parallel IV shift)",
            "",
            "| IV shift | Dealer flow (repriced) | Linear estimate | Direction |",
            "| --- | --- | --- | --- |",
        ]
        for row in result.vanna.frame.to_dict("records"):
            lines.append(
                f"| {row['iv_shift_points']:+.1f} pts | {_money(row['hedge_flow'])} "
                f"| {_money(row['linear_estimate'])} | {row['direction']} |"
            )
        lines.append("")

    lines += [
        "## Assumptions and data quality",
        "",
        f"- {exposures['convention']}",
        f"- Rate {exposures['config']['rate']:.3f}, dividend yield {exposures['config']['div_yield']:.3f}, "
        f"multiplier {exposures['config']['contract_multiplier']:.0f}",
        f"- Filters: max DTE {exposures['config']['max_dte']}, "
        f"strike window ±{(exposures['config']['strike_window'] or 0) * 100:.0f}%",
        f"- Row accounting: {exposures['excluded']}",
        "",
        "> Open interest is prior-session official and quotes may be delayed. These exposures "
        "shade the probability distribution of outcomes; they are not a floor, a ceiling, or a "
        "signal. A genuine shock overrides mechanical flow.",
        "",
    ]
    if result.regime.notes:
        lines += ["### Notes", ""] + [f"- {n}" for n in result.regime.notes] + [""]

    return "\n".join(lines)


def render_json(result: AnalysisResult, *, indent: int = 2) -> str:
    """Complete analysis as JSON."""
    return json.dumps(result.summary(), indent=indent, default=str)


def render_html(
    result: AnalysisResult,
    *,
    chart_paths: Optional[Sequence[Path]] = None,
) -> str:
    """Self-contained HTML report with charts embedded as base64 data URIs."""
    markdown = render_markdown(result)
    body = _markdown_to_html(markdown)

    images = ""
    for path in chart_paths or []:
        p = Path(path)
        if not p.exists():
            continue
        encoded = base64.b64encode(p.read_bytes()).decode("ascii")
        images += (
            f'<figure><img alt="{p.stem}" src="data:image/png;base64,{encoded}">'
            f"<figcaption>{p.stem.replace('_', ' ')}</figcaption></figure>\n"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{result.underlying} dealer-flow report — {result.as_of:%Y-%m-%d %H:%M} UTC</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin: 0; padding: 2.5rem 6%; background: #0f1116; color: #e6e6e6;
         font: 15px/1.65 ui-sans-serif, -apple-system, "Segoe UI", Roboto, sans-serif; }}
  h1 {{ font-size: 1.9rem; margin: 0 0 .4rem; letter-spacing: -.02em; }}
  h2 {{ font-size: 1.25rem; margin: 2.4rem 0 .8rem; padding-bottom: .35rem;
        border-bottom: 1px solid #2a2f3a; }}
  h3 {{ font-size: 1.02rem; margin: 1.6rem 0 .5rem; color: #b9c0d0; }}
  table {{ border-collapse: collapse; width: 100%; margin: .8rem 0 1.4rem; font-size: 13.5px; }}
  th, td {{ text-align: left; padding: .45rem .7rem; border-bottom: 1px solid #232833; }}
  th {{ color: #8b93a7; font-weight: 600; text-transform: uppercase; font-size: 11px;
        letter-spacing: .05em; }}
  td:nth-child(n+2) {{ font-variant-numeric: tabular-nums; }}
  code {{ background: #1a1e27; padding: .1rem .35rem; border-radius: 3px; font-size: 12.5px; }}
  blockquote {{ margin: 1.2rem 0; padding: .8rem 1.1rem; border-left: 3px solid #4da3ff;
                background: #151922; color: #b9c0d0; }}
  figure {{ margin: 1.6rem 0; }}
  figure img {{ width: 100%; border: 1px solid #2a2f3a; border-radius: 6px; }}
  figcaption {{ color: #8b93a7; font-size: 12px; margin-top: .4rem; text-transform: capitalize; }}
  ul {{ padding-left: 1.2rem; }}
  li {{ margin: .3rem 0; }}
  strong {{ color: #fff; }}
</style>
</head>
<body>
{body}
{f"<h2>Charts</h2>{images}" if images else ""}
</body>
</html>
"""


def _markdown_to_html(markdown: str) -> str:
    """Minimal Markdown -> HTML for the subset :func:`render_markdown` emits.

    A dependency-free converter handling headings, tables, lists, blockquotes, bold and
    inline code. Deliberately not a general Markdown implementation — it only has to render
    output this module produces, and pulling in a full parser for that is not a good trade.
    """
    html: List[str] = []
    in_table = False
    in_list = False

    def close_blocks() -> None:
        nonlocal in_table, in_list
        if in_table:
            html.append("</tbody></table>")
            in_table = False
        if in_list:
            html.append("</ul>")
            in_list = False

    for raw in markdown.splitlines():
        line = raw.rstrip()
        if not line:
            close_blocks()
            continue

        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue  # separator row
            if not in_table:
                html.append("<table><thead><tr>")
                html.extend(f"<th>{_inline(c)}</th>" for c in cells)
                html.append("</tr></thead><tbody>")
                in_table = True
            else:
                html.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in cells) + "</tr>")
            continue

        close_blocks()

        if line.startswith("### "):
            html.append(f"<h3>{_inline(line[4:])}</h3>")
        elif line.startswith("## "):
            html.append(f"<h2>{_inline(line[3:])}</h2>")
        elif line.startswith("# "):
            html.append(f"<h1>{_inline(line[2:])}</h1>")
        elif line.startswith("> "):
            html.append(f"<blockquote>{_inline(line[2:])}</blockquote>")
        elif line.startswith("- "):
            if not in_list:
                html.append("<ul>")
                in_list = True
            html.append(f"<li>{_inline(line[2:])}</li>")
        else:
            html.append(f"<p>{_inline(line)}</p>")

    close_blocks()
    return "\n".join(html)


def _inline(text: str) -> str:
    """Escape HTML then apply bold, italic and inline-code spans."""
    import re

    out = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    out = out.replace("&amp;nbsp;", "&nbsp;")
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    out = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", out)
    return re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", out)


def write_report(
    result: AnalysisResult,
    out_dir: Path,
    *,
    fmt: str = "markdown",
    chart_paths: Optional[Iterable[Path]] = None,
    filename: Optional[str] = None,
) -> Path:
    """Render and write a report. Returns the path written."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = result.as_of.strftime("%Y%m%d_%H%M")
    fmt = fmt.lower()

    if fmt in ("markdown", "md"):
        content, suffix = render_markdown(result), "md"
    elif fmt == "json":
        content, suffix = render_json(result), "json"
    elif fmt == "html":
        content, suffix = render_html(result, chart_paths=list(chart_paths or [])), "html"
    else:
        raise ValueError(f"unknown report format {fmt!r} (use markdown, json, or html)")

    path = out_dir / (filename or f"{result.underlying}_{stamp}.{suffix}")
    path.write_text(content, encoding="utf-8")
    log.info("wrote %s report to %s", fmt, path)
    return path
