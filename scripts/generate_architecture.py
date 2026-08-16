#!/usr/bin/env python3
"""Generate the system architecture diagram in Visio, SVG and PNG from one model.

Why generate rather than hand-draw
----------------------------------
A diagram drawn once in a GUI is stale the moment a module moves. The node and edge lists
below are the single source of truth, and all three output formats are rendered from them, so
updating the architecture picture is a code change reviewed like any other.

    python scripts/generate_architecture.py            # writes all three into docs/
    python scripts/generate_architecture.py --check     # validate the .vsdx package only

Formats
-------
``docs/architecture.vsdx``
    A real Visio package (OPC/ZIP + VisioDocument XML). Shapes are editable: move them,
    restyle them, add your own. Written by hand rather than by a library because no
    open-source Python library *writes* VSDX.
``docs/architecture.svg``
    Opens in any browser, and Visio can import it (File ▸ Open ▸ SVG) if you prefer to start
    from vector shapes. Also the version to embed in docs.
``docs/architecture.png``
    Raster copy for the README and for pasting into a chat or a slide.

Coordinate system
-----------------
The model is defined in **inches with a bottom-left origin**, which is Visio's native system.
The SVG and PNG writers flip the Y axis; nothing else has to think about it.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from xml.etree import ElementTree

# ---------------------------------------------------------------------------- geometry
PAGE_W = 18.0  # inches
PAGE_H = 13.6
PX_PER_IN = 96.0

# The title needs its own margin, and band labels need a gutter that boxes never enter —
# otherwise the first row of shapes sits on top of the band caption, which is exactly what the
# first draft of this diagram did.
TITLE_H = 1.25
MARGIN = 0.55
GUTTER_W = 1.65
CONTENT_X0 = MARGIN + GUTTER_W + 0.18
CONTENT_X1 = PAGE_W - MARGIN - 0.18
CONTENT_W = CONTENT_X1 - CONTENT_X0

# ---------------------------------------------------------------------------- palette
PALETTE = {
    "external": ("#1c2733", "#4da3ff", "#dbe9ff"),  # fill, stroke, text
    "provider": ("#16281f", "#3ddc84", "#d6f7e6"),
    "store": ("#2a2413", "#ffc857", "#ffeec2"),
    "core": ("#1a1e27", "#8b93a7", "#e6e6e6"),
    "orchestration": ("#12222e", "#4da3ff", "#dbe9ff"),
    "interface": ("#241a2e", "#c9a3ff", "#eadcff"),
    "output": ("#151922", "#8b93a7", "#c7cdd9"),
    "deploy": ("#2a1414", "#ff8a8a", "#ffd6d6"),
    "band": ("#0f1116", "#232833", "#8b93a7"),
}
BG = "#0b0d12"
EDGE_COLOR = "#6b7488"
EDGE_STRONG = "#4da3ff"


@dataclass
class Node:
    key: str
    title: str
    subtitle: str
    kind: str
    x: float  # centre, inches from left
    y: float  # centre, inches from BOTTOM
    w: float
    h: float = 0.85

    @property
    def left(self) -> float:
        return self.x - self.w / 2

    @property
    def right(self) -> float:
        return self.x + self.w / 2

    @property
    def top(self) -> float:
        return self.y + self.h / 2

    @property
    def bottom(self) -> float:
        return self.y - self.h / 2


@dataclass
class Band:
    label: str
    y: float  # centre
    h: float
    note: str = ""


@dataclass
class Edge:
    src: str
    dst: str
    label: str = ""
    strong: bool = False
    # Route around the direct path when two boxes are not vertically aligned.
    waypoint_x: Optional[float] = None


@dataclass
class Model:
    bands: List[Band] = field(default_factory=list)
    nodes: List[Node] = field(default_factory=list)
    edges: List[Edge] = field(default_factory=list)

    def node(self, key: str) -> Node:
        for n in self.nodes:
            if n.key == key:
                return n
        raise KeyError(key)


# ---------------------------------------------------------------------------- the model
def _stack_bands(specs: List[Tuple[str, float, str]], gap: float = 0.26) -> Dict[str, Band]:
    """Stack bands top-down inside the drawing area and return them by key."""
    top = PAGE_H - TITLE_H
    bottom = MARGIN + 0.30
    total_h = sum(h for _, h, _ in specs)
    total_gap = gap * (len(specs) - 1)
    available = top - bottom
    # Distribute any slack evenly so the stack always fills the page cleanly.
    extra = max(0.0, available - total_h - total_gap) / len(specs)

    bands: Dict[str, Band] = {}
    cursor = top
    for key, height, note in specs:
        h = height + extra
        centre = cursor - h / 2
        bands[key] = Band(key.upper().replace("_", " "), centre, h, note)
        cursor -= h + gap
    return bands


def _row(
    model: Model,
    items: Sequence[Tuple[str, str, str, float]],
    y: float,
    kind: str,
    height: float = 0.95,
) -> None:
    """Lay a row of boxes across the content area with even gaps.

    Widths are relative weights, rescaled to fill the row — so adding a box never requires
    re-tuning every other width by hand.
    """
    weights = [w for *_, w in items]
    gap = 0.34
    usable = CONTENT_W - gap * (len(items) - 1)
    scale = usable / sum(weights)

    x = CONTENT_X0
    for key, title, sub, weight in items:
        w = weight * scale
        model.nodes.append(Node(key, title, sub, kind, x + w / 2, y, w, height))
        x += w + gap


def _full(
    model: Model, key: str, title: str, sub: str, y: float, kind: str, height: float = 0.95
) -> None:
    """One box spanning the whole content width."""
    model.nodes.append(
        Node(key, title, sub, kind, (CONTENT_X0 + CONTENT_X1) / 2, y, CONTENT_W, height)
    )


def build_model() -> Model:
    """The architecture, as data. Edit here; every format follows."""
    m = Model()

    bands = _stack_bands(
        [
            ("external data", 1.05, "fetched on a schedule"),
            ("providers", 1.00, "first success wins\nnever merged"),
            ("storage", 1.05, "persisted before\nanalytics run"),
            ("analytics core", 2.60, "pure functions\ndeterministic"),
            ("orchestration", 1.00, "the public API"),
            ("interfaces", 1.05, "CLI · scheduler\nweb · library"),
            ("outputs", 1.05, ""),
            ("deployment", 1.00, "Docker Compose\nbehind nginx"),
        ]
    )
    m.bands = list(bands.values())

    _row(
        m,
        [
            (
                "cboe",
                "CBOE delayed quotes",
                "free · no key · ~15 min\nreal OI + IV · DEFAULT",
                1.32,
            ),
            ("yfin", "yfinance", "fallback\nthinner IV", 0.95),
            ("tradier", "Tradier", "real-time\nAPI key", 0.90),
            ("polygon", "Polygon.io", "real-time\nAPI key", 0.90),
            ("fixture", "Fixture files", "offline replay\nevery test", 0.98),
        ],
        bands["external data"].y,
        "external",
    )

    _full(
        m,
        "providers",
        "providers/  —  registry + ordered fallback",
        "tries each in order · first success wins · every snapshot tagged with its source\n"
        "→ ChainSnapshot (immutable · validated · IV never imputed)",
        bands["providers"].y,
        "provider",
    )

    _full(
        m,
        "store",
        "store.py  —  SQLite (WAL) + optional Parquet mirror",
        "snapshots · contracts · metrics · alerts      idempotent on (symbol, source, as_of)\n"
        "day-over-day OI deltas · point-in-time replay · alert cooldown state",
        bands["storage"].y,
        "store",
        1.05,
    )

    core = bands["analytics core"]
    _row(
        m,
        [
            ("greeks", "greeks.py", "Δ Γ vega vanna charm\nanalytic · vectorised", 1.0),
            ("exposure", "exposure.py", "GEX VEX CHEX DEX\ndealer-signed dollars", 1.0),
            ("levels", "levels.py", "zero gamma (repriced)\nwalls · max pain", 1.0),
            ("flows", "flows.py", "charm decay path\nvanna scenario ladder", 1.0),
        ],
        core.y + 0.60,
        "core",
        0.92,
    )
    _row(
        m,
        [
            (
                "cal",
                "marketcal + expirations",
                "VIX exp · SPX OpEx\ncycle phase · flow vacuum",
                1.10,
            ),
            ("term", "termstructure.py", "ATM IV curve\ncontango / backwardation", 1.0),
            ("regime", "regime.py", "five signals → one read\nnarrative + conviction", 1.0),
            ("strategy", "strategy.py", "candidate structures\ngating · risk · payoff", 1.0),
        ],
        core.y - 0.60,
        "core",
        0.92,
    )

    _full(
        m,
        "analysis",
        "analysis.py  —  analyze()   ·   analyze_snapshot()",
        "fetch → store → exposures → levels → term → charm → vanna → regime      "
        "→ AnalysisResult  (6 KB JSON)",
        bands["orchestration"].y,
        "orchestration",
    )

    _row(
        m,
        [
            (
                "cli",
                "cli.py  (Typer)",
                "analyze · levels · charm-decay\nvanna-scenarios · strategy · report",
                1.20,
            ),
            (
                "watch",
                "watch.py  (APScheduler)",
                "market-hours loop\nINGESTER — writes the store",
                1.05,
            ),
            (
                "web",
                "web/  (FastAPI + HTMX + ECharts)",
                "READER — reads the store\nauth · CSRF · SSE · rate limits",
                1.20,
            ),
            ("lib", "library API", "import dealerflow\nnotebooks · your code", 0.75),
        ],
        bands["interfaces"].y,
        "interface",
    )

    _row(
        m,
        [
            ("charts", "charts.py", "matplotlib PNG\nprofiles · heatmaps · payoffs", 1.05),
            ("report", "report.py", "Markdown · JSON\nself-contained HTML", 0.95),
            ("alerts", "alerts/", "declarative YAML rules\nconsole file discord slack email", 1.20),
            ("browser", "Browser UI", "interactive charts\nlive updates via SSE", 0.95),
        ],
        bands["outputs"].y,
        "output",
    )

    _full(
        m,
        "deploy",
        "Docker Compose:    nginx (TLS · rate limits · X-Forwarded-For)    →    web   +   watch",
        "shared data volume · healthchecks · non-root · verified SQLite backups · "
        "one worker (the refresh limiter is in-process)",
        bands["deployment"].y,
        "deploy",
    )

    # --- edges
    for key in ("cboe", "yfin", "tradier", "polygon", "fixture"):
        m.edges.append(Edge(key, "providers"))

    m.edges.append(Edge("providers", "store", "persist snapshot", strong=True))
    m.edges.append(Edge("store", "greeks", "load + replay", strong=True))
    m.edges.append(Edge("regime", "analysis", "", strong=True))
    m.edges.append(Edge("strategy", "analysis"))
    m.edges.append(Edge("analysis", "cli"))
    m.edges.append(Edge("analysis", "watch"))
    m.edges.append(Edge("analysis", "web"))
    m.edges.append(Edge("analysis", "lib"))
    m.edges.append(Edge("cli", "charts"))
    m.edges.append(Edge("cli", "report"))
    m.edges.append(Edge("watch", "alerts"))
    m.edges.append(Edge("web", "browser"))
    m.edges.append(Edge("web", "deploy"))
    m.edges.append(Edge("watch", "deploy"))

    # intra-core pipeline
    m.edges.append(Edge("greeks", "exposure"))
    m.edges.append(Edge("exposure", "levels"))
    m.edges.append(Edge("levels", "flows"))
    m.edges.append(Edge("cal", "term"))
    m.edges.append(Edge("term", "regime"))
    m.edges.append(Edge("regime", "strategy"))

    return m


# ---------------------------------------------------------------------------- routing
def edge_points(model: Model, edge: Edge) -> List[Tuple[float, float]]:
    """Return the polyline for an edge, in inches (bottom-left origin)."""
    a, b = model.node(edge.src), model.node(edge.dst)

    # Same band (horizontal neighbours): straight side-to-side.
    if abs(a.y - b.y) < 0.05:
        if a.x < b.x:
            return [(a.right, a.y), (b.left, b.y)]
        return [(a.left, a.y), (b.right, b.y)]

    # Different bands: leave the bottom, enter the top (or vice versa), with an elbow.
    if a.y > b.y:
        start = (a.x, a.bottom)
        end = (b.x, b.top)
    else:
        start = (a.x, a.top)
        end = (b.x, b.bottom)

    if abs(a.x - b.x) < 0.05:
        return [start, end]

    mid_y = (start[1] + end[1]) / 2
    return [start, (start[0], mid_y), (end[0], mid_y), end]


# ---------------------------------------------------------------------------- SVG
def write_svg(model: Model, path: Path) -> Path:
    """Hand-written SVG. Visio can import it; browsers render it directly."""

    def px(v: float) -> float:
        return round(v * PX_PER_IN, 2)

    def fy(y: float) -> float:
        """Flip Y: model is bottom-left origin, SVG is top-left."""
        return round((PAGE_H - y) * PX_PER_IN, 2)

    width_px, height_px = px(PAGE_W), px(PAGE_H)
    out: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}" height="{height_px}" '
        f'viewBox="0 0 {width_px} {height_px}" font-family="Segoe UI, Helvetica, Arial, sans-serif">',
        "<defs>",
        '  <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        'markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{EDGE_COLOR}"/></marker>',
        '  <marker id="arrow-strong" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" '
        'markerHeight="8" orient="auto-start-reverse">'
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{EDGE_STRONG}"/></marker>',
        "</defs>",
        f'<rect width="{width_px}" height="{height_px}" fill="{BG}"/>',
    ]

    # title
    out.append(
        f'<text x="{px(MARGIN)}" y="{px(0.68)}" fill="#e6e6e6" font-size="30" '
        f'font-weight="700" letter-spacing="-0.5">dealerflow — system architecture</text>'
    )
    out.append(
        f'<text x="{px(MARGIN + 0.03)}" y="{px(1.00)}" fill="#8b93a7" font-size="14">'
        f"dealer hedging-flow monitor for equity index options   ·   "
        f"generated {dt.date.today().isoformat()}   ·   scripts/generate_architecture.py</text>"
    )

    # bands
    for band in model.bands:
        fill, stroke, text = PALETTE["band"]
        y_top = fy(band.y + band.h / 2)
        out.append(
            f'<rect x="{px(MARGIN)}" y="{y_top}" width="{px(PAGE_W - 2 * MARGIN)}" '
            f'height="{px(band.h)}" rx="10" fill="#12141b" stroke="{stroke}" stroke-width="1"/>'
        )
        # Label and note live in the reserved gutter, which no box ever enters.
        out.append(
            f'<text x="{px(MARGIN + 0.22)}" y="{y_top + 22}" fill="{text}" font-size="11" '
            f'font-weight="700" letter-spacing="1.3">{band.label}</text>'
        )
        for i, line in enumerate(band.note.split("\n") if band.note else []):
            out.append(
                f'<text x="{px(MARGIN + 0.22)}" y="{y_top + 40 + i * 13}" fill="#5d6577" '
                f'font-size="9.5">{_esc(line)}</text>'
            )

    # edges first, so boxes sit on top
    for edge in model.edges:
        pts = edge_points(model, edge)
        d = " ".join(("M" if i == 0 else "L") + f" {px(x)} {fy(y)}" for i, (x, y) in enumerate(pts))
        colour = EDGE_STRONG if edge.strong else EDGE_COLOR
        marker = "arrow-strong" if edge.strong else "arrow"
        out.append(
            f'<path d="{d}" fill="none" stroke="{colour}" '
            f'stroke-width="{2.0 if edge.strong else 1.3}" '
            f'marker-end="url(#{marker})" opacity="{0.95 if edge.strong else 0.6}"/>'
        )
        if edge.label:
            mx = sum(p[0] for p in pts) / len(pts)
            my = sum(p[1] for p in pts) / len(pts)
            out.append(
                f'<text x="{px(mx) + 10}" y="{fy(my) - 7}" fill="{colour}" font-size="11" '
                f'font-style="italic">{_esc(edge.label)}</text>'
            )

    # nodes
    for node in model.nodes:
        fill, stroke, text = PALETTE[node.kind]
        out.append(
            f'<rect x="{px(node.left)}" y="{fy(node.top)}" width="{px(node.w)}" '
            f'height="{px(node.h)}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>'
        )
        lines = node.subtitle.split("\n") if node.subtitle else []
        title_y = fy(node.top) + (26 if lines else px(node.h) / 2 + 6)
        out.append(
            f'<text x="{px(node.x)}" y="{title_y}" fill="{text}" font-size="14.5" '
            f'font-weight="600" text-anchor="middle">{_esc(node.title)}</text>'
        )
        for i, line in enumerate(lines):
            out.append(
                f'<text x="{px(node.x)}" y="{title_y + 19 + i * 15}" fill="#93a0b5" '
                f'font-size="11.5" text-anchor="middle">{_esc(line)}</text>'
            )

    # legend
    lx, ly = MARGIN + 0.05, 0.26
    out.append(
        f'<text x="{px(lx)}" y="{fy(ly)}" fill="#5d6577" font-size="11">'
        "Blue arrows = the primary data path.  The web app READS the store; the watch loop "
        "WRITES it — page loads never hit a provider.</text>"
    )

    out.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out), encoding="utf-8")
    return path


def _esc(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


# ---------------------------------------------------------------------------- PNG
def write_png(model: Model, path: Path, dpi: int = 130) -> Path:
    """Raster copy via matplotlib, for the README and for pasting into slides."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from matplotlib.path import Path as MPath

    fig, ax = plt.subplots(figsize=(PAGE_W, PAGE_H), dpi=dpi)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, PAGE_W)
    ax.set_ylim(0, PAGE_H)
    ax.axis("off")

    ax.text(
        MARGIN,
        PAGE_H - 0.55,
        "dealerflow — system architecture",
        color="#e6e6e6",
        fontsize=21,
        fontweight="bold",
        va="center",
    )
    ax.text(
        MARGIN + 0.03,
        PAGE_H - 0.90,
        f"dealer hedging-flow monitor for equity index options   ·   generated "
        f"{dt.date.today().isoformat()}",
        color="#8b93a7",
        fontsize=9.5,
        va="center",
    )

    for band in model.bands:
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (MARGIN, band.y - band.h / 2),
                PAGE_W - 2 * MARGIN,
                band.h,
                boxstyle="round,pad=0,rounding_size=0.10",
                facecolor="#12141b",
                edgecolor="#232833",
                linewidth=1.0,
                zorder=1,
            )
        )
        ax.text(
            MARGIN + 0.22,
            band.y + band.h / 2 - 0.20,
            band.label,
            color="#8b93a7",
            fontsize=8,
            fontweight="bold",
            va="center",
            zorder=2,
        )
        for i, line in enumerate(band.note.split("\n") if band.note else []):
            ax.text(
                MARGIN + 0.22,
                band.y + band.h / 2 - 0.42 - i * 0.15,
                line,
                color="#5d6577",
                fontsize=7,
                va="center",
                zorder=2,
            )

    for edge in model.edges:
        pts = edge_points(model, edge)
        colour = EDGE_STRONG if edge.strong else EDGE_COLOR
        codes = [MPath.MOVETO] + [MPath.LINETO] * (len(pts) - 1)
        ax.add_patch(
            mpatches.PathPatch(
                MPath(pts, codes),
                facecolor="none",
                edgecolor=colour,
                linewidth=1.6 if edge.strong else 1.0,
                alpha=0.95 if edge.strong else 0.55,
                zorder=2,
            )
        )
        ax.annotate(
            "",
            xy=pts[-1],
            xytext=pts[-2],
            arrowprops={
                "arrowstyle": "-|>",
                "color": colour,
                "linewidth": 1.6 if edge.strong else 1.0,
                "alpha": 0.95 if edge.strong else 0.55,
            },
            zorder=2,
        )
        if edge.label:
            mx = sum(p[0] for p in pts) / len(pts)
            my = sum(p[1] for p in pts) / len(pts)
            ax.text(
                mx + 0.12,
                my + 0.09,
                edge.label,
                color=colour,
                fontsize=8,
                style="italic",
                va="center",
                zorder=3,
            )

    for node in model.nodes:
        fill, stroke, text = PALETTE[node.kind]
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (node.left, node.bottom),
                node.w,
                node.h,
                boxstyle="round,pad=0,rounding_size=0.08",
                facecolor=fill,
                edgecolor=stroke,
                linewidth=1.3,
                zorder=3,
            )
        )
        lines = node.subtitle.split("\n") if node.subtitle else []
        title_y = node.top - 0.22 if lines else node.y
        ax.text(
            node.x,
            title_y,
            node.title,
            color=text,
            fontsize=9.5,
            fontweight="600",
            ha="center",
            va="center",
            zorder=4,
        )
        for i, line in enumerate(lines):
            ax.text(
                node.x,
                title_y - 0.21 - i * 0.17,
                line,
                color="#93a0b5",
                fontsize=7.6,
                ha="center",
                va="center",
                zorder=4,
            )

    ax.text(
        MARGIN + 0.05,
        0.24,
        "Blue arrows = the primary data path.  The web app READS the store; the watch "
        "loop WRITES it — page loads never hit a provider.",
        color="#5d6577",
        fontsize=8.5,
        va="center",
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=BG, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------- VSDX
VISIO_NS = "http://schemas.microsoft.com/office/visio/2012/main"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
DOC_REL = "http://schemas.microsoft.com/visio/2010/relationships/document"
PAGE_REL = "http://schemas.microsoft.com/visio/2010/relationships/page"
PAGES_REL = "http://schemas.microsoft.com/visio/2010/relationships/pages"
CORE_REL = "http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties"
APP_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties"


def _cell(name: str, value: str) -> str:
    return f'<Cell N="{name}" V="{value}"/>'


def _rect_geometry() -> str:
    """A closed rectangle in relative coordinates, which is how Visio stores box geometry."""
    rows = [
        '<Row T="RelMoveTo" IX="1"><Cell N="X" V="0"/><Cell N="Y" V="0"/></Row>',
        '<Row T="RelLineTo" IX="2"><Cell N="X" V="1"/><Cell N="Y" V="0"/></Row>',
        '<Row T="RelLineTo" IX="3"><Cell N="X" V="1"/><Cell N="Y" V="1"/></Row>',
        '<Row T="RelLineTo" IX="4"><Cell N="X" V="0"/><Cell N="Y" V="1"/></Row>',
        '<Row T="RelLineTo" IX="5"><Cell N="X" V="0"/><Cell N="Y" V="0"/></Row>',
    ]
    return (
        '<Section N="Geometry" IX="0">'
        + _cell("NoFill", "0")
        + _cell("NoLine", "0")
        + "".join(rows)
        + "</Section>"
    )


def _polyline_geometry(
    points: Sequence[Tuple[float, float]], x0: float, y0: float, w: float, h: float
) -> str:
    """Absolute polyline expressed relative to the connector shape's bounding box."""
    rows = []
    for i, (px_, py) in enumerate(points):
        rx = 0.0 if w == 0 else (px_ - x0) / w
        ry = 0.0 if h == 0 else (py - y0) / h
        kind = "RelMoveTo" if i == 0 else "RelLineTo"
        rows.append(
            f'<Row T="{kind}" IX="{i + 1}">'
            f'<Cell N="X" V="{rx:.6f}"/><Cell N="Y" V="{ry:.6f}"/></Row>'
        )
    return (
        '<Section N="Geometry" IX="0">'
        + _cell("NoFill", "1")
        + _cell("NoLine", "0")
        + "".join(rows)
        + "</Section>"
    )


def _shape_xml(shape_id: int, node: Node) -> str:
    fill, stroke, text = PALETTE[node.kind]
    label = node.title + (("\n" + node.subtitle) if node.subtitle else "")
    return (
        f'<Shape ID="{shape_id}" NameU="{node.key}" Name="{node.key}" Type="Shape" '
        f'LineStyle="0" FillStyle="0" TextStyle="0">'
        + _cell("PinX", f"{node.x:.4f}")
        + _cell("PinY", f"{node.y:.4f}")
        + _cell("Width", f"{node.w:.4f}")
        + _cell("Height", f"{node.h:.4f}")
        + _cell("LocPinX", f"{node.w / 2:.4f}")
        + _cell("LocPinY", f"{node.h / 2:.4f}")
        + _cell("Angle", "0")
        + _cell("FillForegnd", fill)
        + _cell("FillBkgnd", fill)
        + _cell("FillPattern", "1")
        + _cell("LineColor", stroke)
        + _cell("LineWeight", "0.013")
        + _cell("Rounding", "0.08")
        + _cell("Char.Color", text)
        + _cell("Char.Size", "9pt")
        + _cell("Para.HorzAlign", "1")
        + _cell("VerticalAlign", "1")
        + _rect_geometry()
        + f"<Text>{_esc(label)}</Text>"
        + "</Shape>"
    )


def _connector_xml(shape_id: int, edge: Edge, points: Sequence[Tuple[float, float]]) -> str:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    w = max(x1 - x0, 0.001)
    h = max(y1 - y0, 0.001)
    colour = EDGE_STRONG if edge.strong else EDGE_COLOR
    return (
        f'<Shape ID="{shape_id}" NameU="edge_{edge.src}_{edge.dst}" '
        f'Name="edge_{edge.src}_{edge.dst}" Type="Shape" LineStyle="0" FillStyle="0" '
        f'TextStyle="0">'
        + _cell("PinX", f"{x0 + w / 2:.4f}")
        + _cell("PinY", f"{y0 + h / 2:.4f}")
        + _cell("Width", f"{w:.4f}")
        + _cell("Height", f"{h:.4f}")
        + _cell("LocPinX", f"{w / 2:.4f}")
        + _cell("LocPinY", f"{h / 2:.4f}")
        + _cell("BeginX", f"{points[0][0]:.4f}")
        + _cell("BeginY", f"{points[0][1]:.4f}")
        + _cell("EndX", f"{points[-1][0]:.4f}")
        + _cell("EndY", f"{points[-1][1]:.4f}")
        + _cell("LineColor", colour)
        + _cell("LineWeight", "0.02" if edge.strong else "0.012")
        + _cell("EndArrow", "4")
        + _cell("Char.Size", "8pt")
        + _cell("Char.Color", colour)
        + _polyline_geometry(points, x0, y0, w, h)
        + (f"<Text>{_esc(edge.label)}</Text>" if edge.label else "")
        + "</Shape>"
    )


def _band_xml(shape_id: int, band: Band) -> str:
    node = Node(
        key=f"band_{shape_id}",
        title="",
        subtitle="",
        kind="band",
        x=PAGE_W / 2,
        y=band.y,
        w=PAGE_W - 2 * MARGIN,
        h=band.h,
    )
    return (
        f'<Shape ID="{shape_id}" NameU="{band.label}" Name="{band.label}" Type="Shape" '
        f'LineStyle="0" FillStyle="0" TextStyle="0">'
        + _cell("PinX", f"{node.x:.4f}")
        + _cell("PinY", f"{node.y:.4f}")
        + _cell("Width", f"{node.w:.4f}")
        + _cell("Height", f"{node.h:.4f}")
        + _cell("LocPinX", f"{node.w / 2:.4f}")
        + _cell("LocPinY", f"{node.h / 2:.4f}")
        + _cell("FillForegnd", "#12141B")
        + _cell("FillPattern", "1")
        + _cell("LineColor", "#232833")
        + _cell("LineWeight", "0.01")
        + _cell("Rounding", "0.1")
        + _cell("Char.Color", "#8B93A7")
        + _cell("Char.Size", "7pt")
        + _cell("Para.HorzAlign", "0")
        + _cell("VerticalAlign", "0")
        + _cell("LeftMargin", "0.08")
        + _cell("TopMargin", "0.03")
        + _rect_geometry()
        + f"<Text>{_esc(band.label)}</Text>"
        + "</Shape>"
    )


def write_vsdx(model: Model, path: Path) -> Path:
    """Write a real Visio package.

    No open-source Python library writes VSDX, so the OPC package is assembled by hand:
    content types, package relationships, the document part, the page collection, and one page
    of shapes. Shapes carry explicit geometry so they render and remain editable in Visio.

    Connectors are drawn as one-dimensional line shapes with Begin/End cells rather than glued
    dynamic connectors — they look and print correctly, and can be re-glued in Visio if you
    want them to follow shapes you move.
    """
    shapes: List[str] = []
    next_id = 1

    for band in model.bands:
        shapes.append(_band_xml(next_id, band))
        next_id += 1
    for edge in model.edges:
        shapes.append(_connector_xml(next_id, edge, edge_points(model, edge)))
        next_id += 1
    for node in model.nodes:
        shapes.append(_shape_xml(next_id, node))
        next_id += 1

    page1 = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<PageContents xmlns="{VISIO_NS}" xml:space="preserve">'
        f"<Shapes>{''.join(shapes)}</Shapes>"
        f"</PageContents>"
    )

    pages = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Pages xmlns="{VISIO_NS}" '
        f'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        f'xml:space="preserve">'
        f'<Page ID="0" NameU="Architecture" Name="Architecture" ViewScale="-1" '
        f'ViewCenterX="{PAGE_W / 2:.4f}" ViewCenterY="{PAGE_H / 2:.4f}">'
        f"<PageSheet>"
        + _cell("PageWidth", f"{PAGE_W:.4f}")
        + _cell("PageHeight", f"{PAGE_H:.4f}")
        + _cell("PageScale", "1")
        + _cell("DrawingScale", "1")
        + _cell("DrawingSizeType", "3")
        + _cell("PageLeftMargin", "0.25")
        + _cell("PageRightMargin", "0.25")
        + _cell("PageTopMargin", "0.25")
        + _cell("PageBottomMargin", "0.25")
        + _cell("PrintPageOrientation", "2")
        + "</PageSheet>"
        '<Rel r:id="rId1"/>'
        "</Page>"
        "</Pages>"
    )

    document = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<VisioDocument xmlns="{VISIO_NS}" '
        f'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        f'xml:space="preserve">'
        f'<DocumentSettings TopPage="0" DefaultTextStyle="0" DefaultLineStyle="0" '
        f'DefaultFillStyle="0" DefaultGuideStyle="0">'
        + _cell("GlueSettings", "9")
        + _cell("SnapSettings", "295")
        + "</DocumentSettings>"
        "<Colors/>"
        "<FaceNames>"
        '<FaceName NameU="Segoe UI" UnicodeRanges="31367 -2147483648 8 0" '
        'CharSets="1073742335 -65536" Panos="2 11 5 2 4 2 4 2 2 3" Flags="325"/>'
        "</FaceNames>"
        "<StyleSheets>"
        '<StyleSheet ID="0" NameU="No Style" Name="No Style">'
        + _cell("LineWeight", "0.01")
        + _cell("LineColor", "#000000")
        + _cell("FillForegnd", "#FFFFFF")
        + _cell("Char.Font", "0")
        + _cell("Char.Size", "9pt")
        + "</StyleSheet>"
        "</StyleSheets>"
        "</VisioDocument>"
    )

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" '
        'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/visio/document.xml" '
        'ContentType="application/vnd.ms-visio.drawing.main+xml"/>'
        '<Override PartName="/visio/pages/pages.xml" '
        'ContentType="application/vnd.ms-visio.pages+xml"/>'
        '<Override PartName="/visio/pages/page1.xml" '
        'ContentType="application/vnd.ms-visio.page+xml"/>'
        '<Override PartName="/docProps/core.xml" '
        'ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
        '<Override PartName="/docProps/app.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
        "</Types>"
    )

    root_rels = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{REL_NS}">'
        f'<Relationship Id="rId1" Type="{DOC_REL}" Target="visio/document.xml"/>'
        f'<Relationship Id="rId2" Type="{CORE_REL}" Target="docProps/core.xml"/>'
        f'<Relationship Id="rId3" Type="{APP_REL}" Target="docProps/app.xml"/>'
        f"</Relationships>"
    )

    doc_rels = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{REL_NS}">'
        f'<Relationship Id="rId1" Type="{PAGES_REL}" Target="pages/pages.xml"/>'
        f"</Relationships>"
    )

    pages_rels = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{REL_NS}">'
        f'<Relationship Id="rId1" Type="{PAGE_REL}" Target="page1.xml"/>'
        f"</Relationships>"
    )

    now = dt.datetime.now(tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    core = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        "<cp:coreProperties "
        'xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        "<dc:title>dealerflow — system architecture</dc:title>"
        "<dc:creator>scripts/generate_architecture.py</dc:creator>"
        "<cp:lastModifiedBy>dealerflow</cp:lastModifiedBy>"
        f'<dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created>'
        f'<dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified>'
        "</cp:coreProperties>"
    )

    app = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        "<Properties "
        'xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" '
        'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">'
        "<Application>Microsoft Visio</Application>"
        "<Company>dealerflow</Company>"
        "</Properties>"
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", root_rels)
        z.writestr("docProps/core.xml", core)
        z.writestr("docProps/app.xml", app)
        z.writestr("visio/document.xml", document)
        z.writestr("visio/_rels/document.xml.rels", doc_rels)
        z.writestr("visio/pages/pages.xml", pages)
        z.writestr("visio/pages/_rels/pages.xml.rels", pages_rels)
        z.writestr("visio/pages/page1.xml", page1)
    return path


# ---------------------------------------------------------------------------- validation
def validate_vsdx(path: Path) -> List[str]:
    """Structurally validate the package. Returns a list of problems (empty means good).

    Cannot prove Visio will like it — only Visio can do that — but it catches every mistake
    that is mechanically detectable: a corrupt zip, malformed XML, a missing required part, a
    relationship pointing at something that is not in the package, or a part with no declared
    content type.
    """
    problems: List[str] = []
    if not path.exists():
        return [f"{path} does not exist"]

    try:
        with zipfile.ZipFile(path) as z:
            bad = z.testzip()
            if bad:
                problems.append(f"corrupt zip entry: {bad}")
            names = set(z.namelist())

            required = {
                "[Content_Types].xml",
                "_rels/.rels",
                "visio/document.xml",
                "visio/_rels/document.xml.rels",
                "visio/pages/pages.xml",
                "visio/pages/_rels/pages.xml.rels",
                "visio/pages/page1.xml",
            }
            for part in sorted(required - names):
                problems.append(f"missing required part: {part}")

            # every XML part must parse
            for name in sorted(names):
                if not name.endswith((".xml", ".rels")):
                    continue
                try:
                    ElementTree.fromstring(z.read(name))
                except ElementTree.ParseError as exc:
                    problems.append(f"malformed XML in {name}: {exc}")

            # relationship targets must resolve inside the package
            for rels_name in [n for n in names if n.endswith(".rels")]:
                base = rels_name.rsplit("_rels/", 1)[0]
                try:
                    root = ElementTree.fromstring(z.read(rels_name))
                except ElementTree.ParseError:
                    continue
                for rel in root:
                    target = rel.attrib.get("Target", "")
                    if (
                        target.startswith(("http://", "https://"))
                        or rel.attrib.get("TargetMode") == "External"
                    ):
                        continue
                    resolved = (base + target).replace("//", "/").lstrip("/")
                    if resolved not in names:
                        problems.append(
                            f"{rels_name}: relationship target does not exist: {resolved}"
                        )

            # content types must cover every part
            if "[Content_Types].xml" not in names:
                return problems
            ct = ElementTree.fromstring(z.read("[Content_Types].xml"))
            defaults = {e.attrib["Extension"].lower() for e in ct if e.tag.endswith("Default")}
            overrides = {e.attrib["PartName"].lstrip("/") for e in ct if e.tag.endswith("Override")}
            for name in sorted(names):
                if name == "[Content_Types].xml":
                    continue
                ext = name.rsplit(".", 1)[-1].lower()
                if ext not in defaults and name not in overrides:
                    problems.append(f"no content type declared for {name}")

            # the page must actually contain shapes
            if "visio/pages/page1.xml" in names:
                page = ElementTree.fromstring(z.read("visio/pages/page1.xml"))
                if sum(1 for _ in page.iter(f"{{{VISIO_NS}}}Shape")) == 0:
                    problems.append("page1.xml contains no shapes")
    except zipfile.BadZipFile as exc:
        problems.append(f"not a valid zip archive: {exc}")

    return problems


# ---------------------------------------------------------------------------- main
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "docs",
        help="Output directory (default: docs/)",
    )
    parser.add_argument(
        "--check", action="store_true", help="Only validate an existing .vsdx and exit."
    )
    args = parser.parse_args(argv)

    vsdx_path = args.out / "architecture.vsdx"

    if args.check:
        problems = validate_vsdx(vsdx_path)
        for problem in problems:
            print(f"  ✗ {problem}")
        print("  ✓ vsdx package is structurally valid" if not problems else "  FAILED")
        return 1 if problems else 0

    model = build_model()
    svg = write_svg(model, args.out / "architecture.svg")
    vsdx = write_vsdx(model, vsdx_path)
    png = write_png(model, args.out / "architecture.png")

    problems = validate_vsdx(vsdx)
    for path in (vsdx, svg, png):
        print(
            f"  wrote {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}"
            f"  ({path.stat().st_size / 1024:.0f} KB)"
        )
    if problems:
        print("\n  vsdx validation problems:")
        for problem in problems:
            print(f"    ✗ {problem}")
        return 1
    print(f"  ✓ vsdx package validated  ({len(model.nodes)} shapes, {len(model.edges)} connectors)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
