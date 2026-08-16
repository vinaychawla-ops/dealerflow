"""Optional local read-only dashboard (``dealerflow serve``).

Requires the ``dashboard`` extra::

    pip install 'dealerflow[dashboard]'

Deliberately minimal and deliberately local:

* Binds to ``127.0.0.1`` by default. Nothing here is authenticated, so do not expose it.
* **Read-only.** It renders what is already in the store; it never fetches or writes. That
  means opening the page cannot burn your provider rate limit or mutate history.
* Server-rendered HTML with no build step and no JavaScript framework, so it works forever.

If you want a richer UI, the store is plain SQLite and the analytics are importable — point
Grafana, Streamlit, or a notebook at it.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Optional

from .config import Settings
from .logging_setup import get_logger
from .store import SnapshotStore

__all__ = ["build_app", "run_server"]

log = get_logger(__name__)


def build_app(settings: Settings) -> Any:
    """Construct the FastAPI application."""
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, JSONResponse

    from .analysis import analyze_snapshot

    api = FastAPI(title="dealerflow", docs_url="/api/docs", version="1.0.0")
    store = SnapshotStore(settings.store_path, parquet_dir=settings.parquet_dir)

    def _latest(symbol: str) -> Optional[Dict[str, Any]]:
        snapshot_id = store.latest_snapshot_id(symbol)
        if snapshot_id is None:
            return None
        snapshot = store.load_snapshot(snapshot_id)
        result = analyze_snapshot(snapshot, settings, snapshot_id=snapshot_id)
        return result.summary()

    @api.get("/api/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "store": store.stats()}

    @api.get("/api/symbols")
    def symbols() -> Dict[str, Any]:
        return {"watchlist": settings.watchlist, "store": store.stats()["by_symbol"]}

    @api.get("/api/analysis/{symbol}")
    def analysis(symbol: str) -> Any:
        payload = _latest(symbol.upper())
        if payload is None:
            return JSONResponse({"error": f"no stored snapshot for {symbol.upper()}"}, 404)
        return payload

    @api.get("/api/history/{symbol}")
    def history(symbol: str, limit: int = 200) -> Any:
        frame = store.metric_history(
            symbol.upper(),
            ["spot", "net_gex", "net_vex", "net_chex", "zero_gamma", "call_wall", "put_wall"],
            limit=limit,
        )
        return frame.to_dict("records") if not frame.empty else []

    @api.get("/", response_class=HTMLResponse)
    def index() -> str:
        cards: List[str] = []
        for symbol in settings.watchlist:
            payload = _latest(symbol)
            if payload is None:
                cards.append(
                    f"<article class='card empty'><h2>{symbol}</h2>"
                    f"<p class='muted'>No stored snapshot. Run "
                    f"<code>dealerflow snapshot {symbol}</code>.</p></article>"
                )
                continue
            cards.append(_render_card(payload))

        stats = store.stats()
        return _PAGE.format(
            cards="\n".join(cards) or "<p class='muted'>Store is empty.</p>",
            snapshots=f"{stats['snapshots']:,}",
            size=stats["size_mb"],
            generated=dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )

    return api


def _render_card(payload: Dict[str, Any]) -> str:
    snap = payload["snapshot"]
    exposures = payload["exposures"]
    levels = payload["levels"]
    regime = payload["regime"]
    cycle = payload["cycle"]

    def bn(value: Optional[float]) -> str:
        return "—" if value is None else f"{value / 1e9:+,.2f}bn"

    def level(key: str) -> str:
        entry = levels.get(key)
        if not entry:
            return "—"
        return f"{entry['level']:,.0f} <span class='muted'>({entry['distance_pct']:+.2f}%)</span>"

    bias_class = {"positive": "pos", "negative": "neg"}.get(regime["flow_bias"], "neutral")
    return f"""
<article class="card">
  <header>
    <h2>{snap["underlying"]} <span class="spot">{snap["spot"]:,.2f}</span></h2>
    <span class="badge {bias_class}">{regime["regime"].replace("_", " ")}</span>
  </header>
  <p class="muted small">{snap["as_of"][:16]} UTC · {snap["source"]} ·
     {exposures["contracts_used"]:,} contracts · conviction {regime["conviction"]:.0%}</p>
  <table>
    <tr><th>Net GEX</th><td>{bn(exposures["totals"]["gex"])} <span class="muted">/1%</span></td></tr>
    <tr><th>Net VEX</th><td>{bn(exposures["totals"]["vex"])} <span class="muted">/vol pt</span></td></tr>
    <tr><th>Net CHEX</th><td>{bn(exposures["totals"]["chex"])} <span class="muted">/day</span></td></tr>
    <tr><th>Zero gamma</th><td>{level("zero_gamma")}</td></tr>
    <tr><th>Call wall</th><td>{level("call_wall")}</td></tr>
    <tr><th>Put wall</th><td>{level("put_wall")}</td></tr>
    <tr><th>Cycle</th><td>{cycle["phase"]} <span class="muted">·
        {cycle["days_to_vix_expiration"]}d to VIX exp, {cycle["days_to_opex"]}d to OpEx</span></td></tr>
  </table>
</article>
"""


_PAGE = """<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>dealerflow</title>
<style>
 :root {{ color-scheme: dark; }}
 body {{ margin:0; padding:2rem 5%; background:#0f1116; color:#e6e6e6;
        font:15px/1.6 ui-sans-serif,-apple-system,"Segoe UI",Roboto,sans-serif; }}
 h1 {{ font-size:1.5rem; margin:0 0 .2rem; letter-spacing:-.02em; }}
 .grid {{ display:grid; gap:1.2rem; grid-template-columns:repeat(auto-fit,minmax(340px,1fr));
         margin-top:1.6rem; }}
 .card {{ background:#151922; border:1px solid #232833; border-radius:10px; padding:1.1rem 1.3rem; }}
 .card.empty {{ opacity:.6; }}
 .card header {{ display:flex; align-items:baseline; justify-content:space-between; gap:.8rem; }}
 .card h2 {{ font-size:1.1rem; margin:0; }}
 .spot {{ font-weight:400; color:#4da3ff; font-variant-numeric:tabular-nums; }}
 .badge {{ font-size:11px; padding:.2rem .5rem; border-radius:4px; background:#232833;
          text-transform:uppercase; letter-spacing:.04em; white-space:nowrap; }}
 .badge.pos {{ background:#173a28; color:#3ddc84; }}
 .badge.neg {{ background:#3a1a1a; color:#ff5c5c; }}
 table {{ width:100%; border-collapse:collapse; margin-top:.7rem; font-size:13.5px; }}
 th {{ text-align:left; font-weight:500; color:#8b93a7; padding:.3rem 0; }}
 td {{ text-align:right; font-variant-numeric:tabular-nums; padding:.3rem 0; }}
 .muted {{ color:#8b93a7; }} .small {{ font-size:12px; }}
 code {{ background:#1a1e27; padding:.1rem .3rem; border-radius:3px; }}
 footer {{ margin-top:2.5rem; color:#8b93a7; font-size:12px; }}
</style></head>
<body>
<h1>dealerflow</h1>
<p class="muted small">Read-only view of the local snapshot store · {snapshots} snapshots · {size} MB</p>
<div class="grid">{cards}</div>
<footer>Generated {generated} · exposures assume dealers are long calls and short puts ·
 open interest is prior-session official</footer>
</body></html>
"""


def run_server(settings: Settings, *, host: str = "127.0.0.1", port: int = 8765) -> None:
    """Run the dashboard with uvicorn."""
    import uvicorn

    log.info("dashboard on http://%s:%d (read-only, unauthenticated)", host, port)
    uvicorn.run(build_app(settings), host=host, port=port, log_level="warning")
