# dealerflow

**Monitor the mechanical dealer hedging flows — gamma, vanna, and charm — that drive short-term equity index price action.**

Options dealers are delta-neutral by mandate, not by choice. When time passes or implied volatility moves, their delta changes even if the index does not, and they must trade the underlying to stay flat. That trading is large, predictable in aggregate, and concentrated around the monthly VIX / SPX expiration cycle. It is a significant part of why an index can grind higher for a week with no news attached to it, and why the market often becomes fragile immediately after expiration.

`dealerflow` quantifies those flows from a live option chain, tells you where the structural levels are, projects the flow forward day by day, and monitors it on a schedule with alerts.

Use it three ways: a **CLI**, a **Python library**, or an **interactive web app** you can run locally and deploy to a VPS. It runs entirely on your own machine or server. The default data feed is **free and needs no API key**.

```
$ dealerflow analyze SPX

╭──────────── 2026-08-15 07:44 UTC · cboe · 10,200 contracts ─────────────╮
│ SPX  7,785.76                                                           │
│ supportive flow regime — flow bias positive, conviction 48%              │
│                                                                         │
│ 4 calendar days before Aug 19 VIX expiration, 6 before Aug 21 SPX OpEx.  │
│ Open interest is still concentrated in the expiring cycle, so charm and  │
│ vanna flow is building rather than fading.                              │
╰─────────────────────────────────────────────────────────────────────────╯
Net dealer exposures
┏━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Metric ┃         Net ┃       Gross ┃ Unit                  ┃
┡━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━┩
│ DEX    │ +2,322.51bn │ +2,322.51bn │ $ of dealer delta     │
│ GEX    │    +58.36bn │   +347.19bn │ per 1% move in spot   │
│ VEX    │    +19.75bn │    +64.07bn │ per 1 vol point of IV │
│ CHEX   │     -9.35bn │    +25.61bn │ per calendar day      │
└────────┴─────────────┴─────────────┴───────────────────────┘
Structural levels
┏━━━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┓
┃ Level        ┃    Price ┃ Distance ┃
┡━━━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━┩
│ zero gamma   │ 7,696.39 │   -1.15% │
│ call wall    │ 7,900.00 │   +1.47% │
│ put wall     │ 7,500.00 │   -3.67% │
└──────────────┴──────────┴──────────┘

Charm projection (10 calendar days, spot and IV held fixed)
  cumulative mechanical dealer buying: +57.89bn  (2.49% of book delta), peak 2026-08-16
Vanna scenarios  net VEX +19.75bn/vol pt
  IV −1 pt → +19.41bn   IV −2 pts → +37.91bn   IV +5 pts → -100.91bn
Term structure  contango (+1.16 vol pts front-to-second), VIX 14.25
```

---

## Table of contents

- [What this actually measures](#what-this-actually-measures)
- [System architecture](#system-architecture)
- [Install](#install)
- [Walkthrough: your first hour](#walkthrough-your-first-hour)
- [VS Code setup](#vs-code-setup)
- [The concepts, briefly](#the-concepts-briefly)
- [Commands](#commands)
- [Web application](#web-application)
- [Strategy expressions](#strategy-expressions)
- [Reading the charts](#reading-the-charts)
- [Configuration reference](#configuration-reference)
- [Alerting](#alerting)
- [Continuous monitoring](#continuous-monitoring)
- [Data sources](#data-sources)
- [Using it as a library](#using-it-as-a-library)
- [Worked example: the August 2026 VIX expiration](#worked-example-the-august-2026-vix-expiration)
- [What this cannot tell you](#what-this-cannot-tell-you)
- [Troubleshooting](#troubleshooting)
- [Development](#development)
- [Project layout](#project-layout)

---

## What this actually measures

For every contract in the chain, `dealerflow` computes the greeks itself (Black-Scholes, from the feed's implied vol), applies a **dealer sign convention**, and scales the result into dollars of underlying that must be traded:

| Metric | What it answers | Unit |
| --- | --- | --- |
| **DEX** | How much delta are dealers carrying? | $ of dealer delta |
| **GEX** | How much must they trade if spot moves 1%? | $ per 1% move |
| **VEX** | How much must they trade if IV moves 1 point? | $ per vol point |
| **CHEX** | How much must they trade if nothing happens but a day passes? | $ per calendar day |

Then it derives:

- **Zero-gamma level** — where dealer hedging flips from stabilising to destabilising, found by *repricing the whole chain* across a ladder of hypothetical spot prices, not by the cumulative-sum shortcut most tools use.
- **Call wall / put wall** — strikes with the largest positive / negative dealer gamma.
- **Charm decay projection** — day-by-day mechanical flow, holding spot and IV fixed, with settlement runoff reported separately from decay.
- **Vanna scenario ladder** — dealer flow across a range of IV shocks, fully repriced (the linear `−VEX × Δσ` estimate is shown alongside so you can see where non-linearity matters).
- **Expiration-cycle position** — days to VIX expiration and SPX OpEx, computed from the exchange rules, plus explicit detection of the **post-OpEx flow vacuum**.
- **A regime read** — five independent signals (gamma, vanna, charm, term structure, cycle) combined into a named regime with a plain-English narrative, each signal shown separately so you can disagree with any of them.
- **Candidate strategy expressions** — concrete structures built from real, liquid strikes whose payoff profile matches the mechanics, with full risk arithmetic and explicit invalidation triggers. See [Strategy expressions](#strategy-expressions). *Not advice, and deliberately no position sizing.*

---

## System architecture

![dealerflow system architecture](docs/architecture.png)

The diagram ships in three formats in **`docs/`**, all generated from one model:

| File | Use it for |
| --- | --- |
| **`docs/architecture.vsdx`** | **Visio.** Real editable shapes — move, restyle, extend, or drop into a deck |
| `docs/architecture.svg` | Any browser; Visio can also import it (File ▸ Open ▸ SVG) |
| `docs/architecture.png` | Pasting into slides, chat, or docs |

Regenerate after a change — the node and edge lists in the script are the single source of
truth, so the picture never silently drifts from the code:

```bash
python scripts/generate_architecture.py           # writes all three into docs/
python scripts/generate_architecture.py --check   # validate the .vsdx package only
```

### How to read it

Data flows top to bottom. **Blue arrows are the primary path.**

1. **External data** → five interchangeable sources. CBOE is the default and needs no key.
2. **Providers** try each in order; the first success wins *whole*. Chains are never merged
   across feeds, and every snapshot is tagged with the source it came from.
3. **Storage** persists every fetch *before* analytics run. This is what makes day-over-day
   open-interest deltas and point-in-time replay possible.
4. **Analytics core** — pure, deterministic functions. Greeks feed exposures, which feed levels
   and flow projections; the calendar and term structure feed the regime read, which feeds
   strategy candidates.
5. **Orchestration** (`analysis.py`) wires the pipeline into one `AnalysisResult`.
6. **Interfaces** — the CLI, the scheduled `watch` loop, the web app, or your own code.
7. **Outputs** — charts, reports, alerts, and the browser UI.
8. **Deployment** — nginx terminates TLS in front of the `web` and `watch` containers.

The single most important relationship on the page: **`watch` writes the store; `web` reads
it.** Page loads never hit a provider. That is why the app stays fast under multiple tabs and
why it cannot become an accidental scraper.

---

## Install

Requires **Python 3.9 or newer**. No database server, no Docker, no cloud account.

```bash
git clone <your-fork-url> dealerflow
cd dealerflow
```

### Option A — pip + venv (works everywhere)

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -e ".[dev]"
```

### Option B — uv (much faster)

```bash
uv venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
uv pip install -e ".[dev]"
```

### Option C — Make

```bash
make install        # creates .venv and installs with dev tools
make install-all    # ...plus every optional extra and the web assets
```

### Option D — pinned requirements files

For a reproducible install without the package extras — this is what the Docker image and CI
effectively pin to:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # core analytics + web app
pip install -r requirements-dev.txt      # ...plus pytest, ruff, mypy
pip install -e . --no-deps               # then the package itself
```

`requirements.txt` holds the **exact versions this build was tested against** (516 tests, ruff
clean, mypy strict clean). `pyproject.toml` remains the source of truth for supported *ranges*;
the requirements files are the lock.

### Optional extras

| Extra | Command | What it adds |
| --- | --- | --- |
| `parquet` | `pip install -e ".[parquet]"` | Columnar mirror of every stored chain — much faster bulk loading for research |
| `yfinance` | `pip install -e ".[yfinance]"` | Fallback chain provider + daily price history |
| `web` | `pip install -e ".[web]"` | Interactive web application (`dealerflow serve`) |
| `dev` | `pip install -e ".[dev]"` | pytest, ruff, mypy |
| `all` | `pip install -e ".[all]"` | Everything |

Verify:

```bash
dealerflow --version
dealerflow calendar          # needs no market data at all
```

---

## Walkthrough: your first hour

Follow this end to end and you will have a populated store, a full read on SPX, candidate
structures, and a live web UI. Every output below is real.

### 1 · Verify the install (no market data needed)

```bash
dealerflow --version
dealerflow calendar
```

```
╭───────────────── cycle position ─────────────────╮
│ Saturday 15 August 2026                          │
│ phase: pre_vixpiration                           │
│                                                  │
│ 4 calendar days before Aug 19 VIX expiration,    │
│ 6 before Aug 21 SPX OpEx. Open interest is still │
│ concentrated in the expiring cycle, so charm and │
│ vanna flow is building rather than fading.       │
╰──────────────────────────────────────────────────╯
┏━━━━━━━━━━━━┳━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━┓
┃ Date       ┃ Day ┃ Event                         ┃  In ┃
┡━━━━━━━━━━━━╇━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━┩
│ 2026-08-19 │ Wed │ VIX expiration (Aug 2026)     │  4d │
│ 2026-08-21 │ Fri │ SPX monthly OpEx (Aug 2026)   │  6d │
│ 2026-09-16 │ Wed │ VIX expiration (Sep 2026)     │ 32d │
│ 2026-09-18 │ Fri │ SPX quarterly OpEx (Sep 2026) │ 34d │
└────────────┴─────┴───────────────────────────────┴─────┘
```

If that works, the install is sound — this command touches no network at all.

### 2 · Set up your config (optional; defaults work)

```bash
cp config.example.yaml config.yaml
cp alerts.example.yaml alerts.yaml
cp .env.example .env            # only needed for paid feeds or alert webhooks
```

Then check what the program actually resolved, with secrets masked:

```bash
dealerflow show-config
```

### 3 · Your first analysis

```bash
dealerflow analyze SPX
```

Read the output in this order:

1. **The panel** — regime, flow bias, conviction, and where you are in the expiration cycle.
2. **Net exposures** — GEX per 1% move, VEX per vol point, CHEX per day. Watch the units.
3. **Structural levels** — is spot above or below zero gamma? How far to the walls?
4. **The projections** — charm flow over the next 10 days, and the vanna ladder.
5. **Signals** — the five components, so you can disagree with any one of them.
6. **The last line** — row accounting. Always read it:

```
rows: 30,042 fetched → 10,200 used (−16,108 outside window, −2,976 no OI, −78 no IV)
```

If "used" is a small fraction of "fetched" for reasons other than your DTE and strike window,
the numbers above it are thin. Charts land in `output/`.

### 4 · Stress-test the biggest assumption

Dealer positioning is inferred, not observed. Run the same analysis under the opposite
convention:

```bash
DEALERFLOW_MARKET__DEALER_CONVENTION=inverted dealerflow analyze SPX --no-charts
```

If your read survives the flip, it rests on something other than the assumption. If it inverts
completely, you have learned exactly how much of it was assumed rather than measured. Do this
early — it calibrates how much weight the rest deserves.

### 5 · Project the mechanical flow

```bash
dealerflow charm-decay SPX --days 12
dealerflow vanna-scenarios SPX --adv 4e11
```

The charm table has three things worth reading: flow **declining** as contracts expire (that is
the flow vacuum forming), **settlement runoff in its own column** (a settlement mechanic, not
decay — excluded from the totals), and **faded non-trading days** whose decay is re-hedged on
the next session.

### 6 · Candidate structures

```bash
dealerflow strategy SPX
```

```
1. Put credit spread 7,500/7,345  bullish  alignment 100%
   net credit $1,435 · max loss $14,065 · capital at risk $14,065 · ~81% OTM
2. Long calendar 7,790C Sep 18/Oct 16 neutral alignment 85%
3. Iron condor 7,345/7,500 — 7,900/8,060 neutral alignment 68%
4. Call credit spread 7,900/8,060 bearish alignment 55%   ← discounted: fights the flow bias
```

Each candidate carries its thesis, what supports it, its risks, and **"thesis is void if…"**
triggers. Read those before the headline numbers. Note this is not advice and does no position
sizing — it reports capital at risk per structure and leaves the sizing arithmetic to you.

### 7 · Start collecting history

One snapshot is a reading; many are a trend. Start the collector:

```bash
dealerflow watch                 # runs on a schedule during market hours
dealerflow watch --once --force  # or a single pass right now, any time of day
```

After a second session you can ask questions no single fetch can answer:

```bash
dealerflow history SPX --chart   # how the zero-gamma level has migrated
dealerflow oi-change SPX         # what customers actually added or closed
```

### 8 · Open the web app

```bash
dealerflow vendor-assets    # one-time: download the front-end libraries
dealerflow serve --open     # → http://localhost:8765
```

Hover any bar to read the exact exposure with its unit, switch between GEX/VEX/CHEX/DEX, filter
by expiry, and use **Flip convention** to re-run the whole analysis under the opposite
assumption in one click. Leave `dealerflow watch` running in another terminal and the pages
update themselves as new snapshots land.

### 9 · Share a result

```bash
dealerflow report SPX --format html    # one self-contained file, charts embedded
```

### Where things end up

| Path | What |
| --- | --- |
| `data/dealerflow.db` | The snapshot store (SQLite). Back this up |
| `data/parquet/` | Optional columnar mirror for research |
| `output/*.png` | Charts |
| `output/*.html` · `*.md` | Reports |
| `output/alerts.jsonl` | Alert audit trail |

All gitignored.

## VS Code setup

The repo ships with `.vscode/` pre-configured. On opening the folder VS Code will offer to install the recommended extensions — accept.

**1. Select the interpreter.** `Ctrl/Cmd+Shift+P` → *Python: Select Interpreter* → choose `./.venv/bin/python`. Everything else keys off this.

**2. Run and debug.** `F5` gives a pre-built list:

| Configuration | What it does |
| --- | --- |
| `analyze SPX` | Full read on SPX |
| `analyze <prompt for symbol>` | Prompts for a ticker |
| `analyze SPX (offline fixture)` | Uses the committed test chain — **no network needed**, ideal for stepping through the maths |
| `charm-decay SPX` | The day-by-day flow projection |
| `vanna-scenarios SPX` | The IV shock ladder |
| `calendar` | Expiration calendar |
| `watch (single pass, ignores market hours)` | One monitoring pass, any time of day |
| `watch (continuous loop)` | The real monitoring loop |
| `report SPX (html)` | Writes the HTML report |
| `pytest: all tests` / `pytest: current file` | Debug into tests |

Set a breakpoint in `src/dealerflow/exposure.py` and launch *analyze SPX (offline fixture)* — you'll step through the exposure engine with a real 324-contract chain and no network dependency.

**3. Tests in the sidebar.** The Testing panel is pre-wired to pytest against `tests/`. Individual tests are runnable and debuggable from the gutter.

**4. Tasks.** `Ctrl/Cmd+Shift+P` → *Tasks: Run Task*:

- `check all` — lint, typecheck, test (the default build task, `Ctrl/Cmd+Shift+B`)
- `test`, `lint`, `format`, `typecheck`, `analyze SPX`, `install (dev)`

**5. Notebooks.** With the Jupyter extension installed, `PYTHONPATH` is already set to `src`, so this works in a fresh notebook:

```python
from dealerflow import analyze
r = analyze("SPX")
r.report.by_strike[["gex", "vex", "chex"]].head(20)
```

---

## The concepts, briefly

If you already know this, skip to [Commands](#commands).

**Dealers hedge, they do not speculate.** A market maker who sells you a put is short a put and immediately sells index futures to neutralise the delta. They now hold two positions whose deltas must stay offset. Anything that changes the option's delta forces a trade in the underlying.

**Gamma** (∂Δ/∂S) — how delta changes when spot moves.
When dealers are net **long** gamma they hedge *against* the move: they sell as the market rises and buy as it falls. That damps realised volatility and produces mean reversion. When they are net **short** gamma, hedging goes *with* the move — selling into weakness, buying into strength — which amplifies trends and creates gap risk. The price at which net gamma changes sign is the **zero-gamma level**, and which side of it you are on matters more than its exact value.

**Vanna** (∂Δ/∂σ) — how delta changes when implied volatility moves.
Dealers are typically short downside puts (customers buy protection) and hedged short the underlying. When IV falls, those put deltas shrink toward zero, so the short hedge is too large and gets bought back: **mechanical buying, with no change in spot and no news**. This is the engine of "the market grinds higher while the VIX bleeds lower". It runs in reverse on a vol spike, which is part of why declines accelerate.

**Charm** (∂Δ/∂t) — how delta changes as time passes.
An out-of-the-money option's delta decays toward zero as expiration approaches. Same mechanism as vanna, different trigger: the dealer's hedge becomes stale simply because a day went by, and they buy back part of it. Charm **accelerates** into expiry, which is why the flow concentrates in expiration week rather than spreading evenly across the month. It also means a weekend delivers three days of decay to be re-hedged on Monday morning.

**Why the expiration cycle matters.** These flows are generated by open interest. When that open interest settles at expiration it leaves the book, and the flow it was generating stops — abruptly. That is the **post-OpEx flow vacuum**: the market loses a mechanical bid it had been leaning on, which is why the days after monthly expiration have a reputation for higher realised volatility and trend changes.

**Why VIX expiration specifically.** VIX measures 30-day forward implied volatility, so VIX contracts expire on the Wednesday **30 days before** the following month's SPX expiration. Settlement runs off a Special Opening Quotation of SPX options that morning, which forces real activity in the SPX book, and the VIX complex unwinding around it removes vega demand. `dealerflow` computes both dates from the exchange rules and reports where you sit relative to them.

---

## Commands

Global options work on every command: `--config PATH`, `--log-level`, `--log-format`, `--version`.

### `analyze` — the main command

```bash
dealerflow analyze SPX                        # full read + charts
dealerflow analyze SPX --no-charts            # text only, faster
dealerflow analyze SPX --json                 # machine-readable (stdout is pure JSON)
dealerflow analyze SPX --charm-days 15        # longer projection horizon
dealerflow analyze SPX --report html          # also write a report
dealerflow analyze SPX --provider tradier     # force a specific feed
dealerflow analyze SPX --no-store             # don't persist the snapshot
```

The last line of output is the **row accounting** — always read it:

```
rows: 30,042 fetched → 10,200 used (−16,788 outside window, −2,976 no OI, −78 no IV)
```

If "used" is a small fraction of "fetched" for reasons other than your DTE/strike window, the numbers below it are thin. IV is **never** imputed, so rows without a usable implied vol are dropped rather than guessed at.

### `levels` — quick structural read

```bash
dealerflow levels SPX
```

```
SPX 7,785.76  2026-08-15 07:44 UTC
  zero gamma       7,696.39   -1.15%
  call wall        7,900.00   +1.47%
  put wall         7,500.00   -3.67%
  max pain         7,500.00   -3.67%
  front magnet     7,850.00   +0.83%

  spot is above zero gamma → long-gamma regime
```

### `charm-decay` — the mechanical flow path

```bash
dealerflow charm-decay SPX --days 12
```

```
┏━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━┳━━━━━━┓
┃ Date       ┃ Session ┃ Charm flow ┃ Cumulative ┃ Settlement runoff ┃ Live ┃
┡━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━╇━━━━━━┩
│ 2026-08-16 │    —    │   +8.98bn  │   +8.98bn  │           +0.00bn │ 10200│
│ 2026-08-17 │    •    │   +8.24bn  │  +17.22bn  │           +0.00bn │ 10200│
│ 2026-08-18 │    •    │   +6.85bn  │  +24.07bn  │          +19.10bn │  9801│
│ 2026-08-19 │    •    │   +6.20bn  │  +30.26bn  │           +7.58bn │  9412│
│ 2026-08-20 │    •    │   +5.50bn  │  +35.77bn  │          +15.02bn │  9032│
│ 2026-08-21 │    •    │   +4.49bn  │  +40.26bn  │           +5.87bn │  8682│
│ 2026-08-22 │    —    │   +4.45bn  │  +44.71bn  │         +557.58bn │  7196│
└────────────┴─────────┴────────────┴────────────┴───────────────────┴──────┘
```

Three things to read here:

1. **Charm flow declines** from $9bn/day to $4.5bn/day as contracts expire and leave the book. That decline *is* the flow vacuum forming.
2. **Settlement runoff is a separate column**, and it is huge on the row after OpEx. That is dealer delta leaving the book because contracts *expired* — a settlement mechanic, not decay. Conflating the two (which is easy to do, and wrong) makes expiration days appear to have 100× the flow they actually have. It is excluded from the charm totals.
3. **Non-trading days are marked `—`.** Time decays over a weekend even though nobody can hedge it, so Monday's re-hedge carries the accumulated decay. Pass `trading_days_only=True` in the library to fold it explicitly.

### `vanna-scenarios` — what an IV move would force

```bash
dealerflow vanna-scenarios SPX
dealerflow vanna-scenarios SPX --adv 5e10     # also express flows as % of dollar ADV
```

The `--adv` flag is the honest way to judge whether a flow is *large*. A $2bn flow is enormous in a single stock and a rounding error in SPX. Both the repriced and linear estimates are shown; large divergence means vanna's non-linearity matters at that shock size.

### `calendar` — where you are in the cycle

```bash
dealerflow calendar --months 4
dealerflow calendar --start 2026-08-15        # as of a specific date
```

### `snapshot` — collect data cheaply

```bash
dealerflow snapshot                # whole watchlist
dealerflow snapshot SPX SPY QQQ
```

Fetches and stores chains **without** running analytics. This is how you build history: run it once a day and within a week you can answer questions no single fetch can.

### `watch` — continuous monitoring

```bash
dealerflow watch                      # the configured watchlist, on schedule
dealerflow watch SPX --interval 30    # every 30 minutes
dealerflow watch --once               # single pass, then exit (for cron)
dealerflow watch --once --force       # ignore market hours (testing)
```

See [Continuous monitoring](#continuous-monitoring).

### `history` and `oi-change` — what changed

```bash
dealerflow history SPX --limit 50 --chart
dealerflow oi-change SPX --top 30
```

`history` shows how exposures and levels have migrated over time. `oi-change` shows day-over-day open-interest change by strike — i.e. **what customers actually added or closed**, which is the closest you get to observing positioning change directly. It needs snapshots from two different sessions (exchange OI publishes once daily), and it never compares across data providers.

### `strategy` — candidate expressions

```bash
dealerflow strategy SPX                       # top 4 candidates + payoff diagrams
dealerflow strategy SPX --dte 45              # target a different expiry
dealerflow strategy SPX --width 3             # 3%-wide wings instead of 2%
dealerflow strategy SPX --top 2 --no-charts   # terse
dealerflow strategy SPX --json                # machine-readable
```

Proposes structures whose payoff profile is consistent with the flow read. See
[Strategy expressions](#strategy-expressions) for how candidates are chosen and what the output
means.

### `report` — shareable output

```bash
dealerflow report SPX --format html        # self-contained, charts embedded as base64
dealerflow report SPX --format markdown    # diff-friendly, good for a trade journal
dealerflow report SPX --format json        # for downstream tooling
```

### `serve`, `hash-password`, `vendor-assets`

```bash
dealerflow serve --open              # interactive web app at localhost:8765
dealerflow serve --host 0.0.0.0      # refuses without a password hash — by design
dealerflow hash-password             # generate credentials for the web app
dealerflow vendor-assets             # download the front-end libraries locally
```

See [Web application](#web-application).

### Housekeeping

```bash
dealerflow store-info          # what's in the database
dealerflow prune --days 400    # delete old snapshots, reclaim space
dealerflow show-config         # effective config after merging all sources (secrets masked)
dealerflow check-rules         # validate alerts.yaml without running anything
dealerflow serve               # local read-only dashboard (needs the dashboard extra)
```

---

## Web application

```bash
pip install -e ".[web]"
dealerflow vendor-assets     # one-time: download the front-end libraries
dealerflow serve --open
```

Opens at `http://localhost:8765`. Server-rendered HTML with HTMX and ECharts — **no build step,
no `node_modules`, no bundler**. The JavaScript libraries are vendored into your own static
directory so the content-security-policy can forbid remote script origins entirely.

### Pages

| Page | What it is for |
| --- | --- |
| **Overview** | One card per watchlist symbol: regime, exposures, levels, cycle position |
| **Flow** | Interactive exposure profile (hover a bar, read the number), charm projection, vanna ladder, term structure, and the five signals |
| **Strategy** | Candidate structures with full risk arithmetic, payoff diagrams, and invalidation triggers |
| **History** | Spot against the migrating zero-gamma level and walls, with net GEX beneath |
| **Calendar** | Expiration cycle. Works with an empty store |
| **Settings** | Effective config (secrets masked), store stats, and session assumptions |

### The architecture decision that matters

**The web app reads from the snapshot store; it does not fetch on page load.**

Measured on a live SPX chain: fetching is **1.34 s and ~13 MB**, while recomputing the analytics
is **0.49 s** and the resulting JSON is **6 KB**. If every page load fetched, three open tabs
would mean three 13 MB pulls of identical delayed data — and a handful of users would turn your
server into an abusive scraper against a free CDN.

So the responsibilities split cleanly:

- `dealerflow watch` is the **ingester** — it fetches on a schedule and writes the store
- the web app is a **reader** — fast, deterministic, cached per `(symbol, snapshot_id, assumptions)`
- **Refresh** is an explicit, rate-limited action, not a side effect of navigating

Run them together:

```bash
dealerflow watch &        # collector
dealerflow serve          # UI
```

### Interactive features the CLI cannot offer

- **Hover any bar** to read the exact exposure with its unit (`$bn / 1%`, `$bn / vol pt`, `$bn / day`)
- **Switch metric** between GEX / VEX / CHEX / DEX without refetching
- **Filter by expiry** to see which expiration carries the risk
- **Flip the dealer convention** with one button — the single most useful control in the app. It
  re-runs the entire analysis under the opposite assumption. If a read survives the flip it rests
  on something other than the assumption; if it inverts, you have learned exactly how much was
  assumed rather than measured
- **Live updates** — the page refreshes itself when the watch loop stores a new snapshot (SSE)
- **Session assumptions** — override rate, dividend yield, DTE and strike window for your session
  only, validated server-side against the same bounds as the config file

### Security

Off by default for local use; mandatory before exposure.

```bash
dealerflow hash-password    # prints DEALERFLOW_WEB__PASSWORD_HASH and a SECRET_KEY
```

Without a password hash the app runs in **open mode** and **refuses to bind to anything but
loopback**. That refusal is the guardrail against the most likely deployment mistake: copying the
local command onto a public server.

With a password set you get scrypt hashing (stdlib, no crypto dependency), signed session
cookies, CSRF on every state-changing request, per-IP login throttling with exponential backoff,
a strict CSP with no inline scripts, and rate-limited refresh so the app cannot hammer the
upstream feed.

### Deploying to a VPS

```bash
cp deploy/.env.example .env      # add the password hash and secret key
docker compose up -d --build
```

Three containers: **web**, **watch**, and **nginx** for TLS. See **[DEPLOY.md](DEPLOY.md)** for
the full runbook — certificates, backups, hardening, and a troubleshooting table.

### JSON API

Every chart is backed by an endpoint, so the app doubles as a local API:

```bash
curl -s localhost:8765/api/analysis/SPX | jq .regime
curl -s "localhost:8765/api/series/exposure/SPX?metric=vex&window=0.05" | jq
curl -s "localhost:8765/api/strategies/SPX?dte=30" | jq '.candidates[].name'
curl -s localhost:8765/api/calendar | jq .cycle.phase
```

## Strategy expressions

`dealerflow strategy SPX` answers a narrow question: **which option structures express this
flow read?** It does not answer "what should I trade?" — that depends on your capital,
concurrent positions, and risk tolerance, none of which this program knows.

Concretely, it will not size a position for you. Every candidate reports **capital at risk per
structure** so you can do that arithmetic yourself.

### How candidates are chosen

1. **Each archetype declares the flow conditions it requires.** A put credit spread wants a
   long-gamma book, positive vanna, supportive charm, and no flow vacuum. A long strangle wants
   the opposite.
2. **Failing a required condition discards the archetype entirely** — it is not merely ranked
   lower. Premium selling does not appear in a short-gamma book or a post-OpEx flow vacuum, and
   there are tests asserting exactly that.
3. **Surviving archetypes are built from real, liquid strikes**, anchored on the structural
   levels the analysis produced: short strikes beyond the walls, long strikes a configurable
   width further out. Legs must clear open-interest and bid/ask-width floors.
4. **Risk metrics come from the payoff curve, numerically** — which is why calendars are handled
   correctly rather than only two-leg verticals.
5. **Candidates are ranked by `alignment`**: how well the structure matches the *mechanics*.
   A structure whose direction fights the flow bias is explicitly discounted and says so.

`alignment` is not a profit forecast. The highest-alignment candidate is not "the best trade".

### What you get per candidate

```
1. Put credit spread 7,500/7,345  bullish  alignment 100%
          Contract           Mid        Bid/Ask       IV         Δ        OI
  SELL    Sep 18 7,500P    39.50    39.10/39.90    15.1%    -0.188    84,430
  BUY     Sep 18 7,345P    25.15    24.80/25.50    17.1%    -0.118       163
   net credit $1,435  ·  max profit $1,435  ·  max loss $14,065  ·
   capital at risk $14,065 per structure  ·  R:R 0.10  ·  ~81% OTM at expiry
   breakeven 7,486  (-3.9%)
   delta +7 sh  gamma -2.0 sh/1%  vega $-173/vol pt  theta $+20/day  charm +0.0 sh/day
   widest leg bid/ask is 6% of the structure price — fill risk, not free money
```

plus, in prose: the **thesis** (why the mechanics support it), what **supports** it (drawn from
the five signals), the **risks**, the **invalidation triggers** ("thesis is void if…"), and
**timing** notes tied to the expiration cycle.

Structure greeks are in trader units, not raw per-share derivatives: `delta_shares` is
share-equivalent exposure, `vega_per_vol_pt` is dollars per vol point, `theta_per_day` is
dollars per calendar day.

### The archetypes

| Archetype | Requires | Expresses |
| --- | --- | --- |
| `put_credit_spread` | long gamma, positive vanna, supportive charm, no vacuum, not backwardated | Sell downside premium beneath the put wall |
| `call_credit_spread` | long gamma, no vacuum, call wall above spot | Lean on the call wall as resistance |
| `iron_condor` | decisively long gamma (balance > 0.10), both walls, no vacuum | Sell the range the dealer book is defending |
| `long_calendar` | contango, long gamma, no vacuum, real decay differential | Harvest front-month decay, own back-month vega |
| `long_put_vertical` | flow vacuum **or** short gamma **or** backwardation | Defined-risk downside once mechanical support is gone |
| `long_strangle` | short gamma **or** backwardation | Own vol while hedging is destabilising |

### Reading the risk numbers honestly

- **`max loss` of `UNBOUNDED`** means exactly that. The payoff curve is still descending at the
  edge of the evaluation window, and the number is not clipped to make it look finite.
- **For a credit spread, capital at risk is the width minus the credit** — not the credit. This
  is the most common way to misread a premium-selling structure, and it is asserted by test.
- **Prices are bid/ask midpoints.** `spread_cost_pct` shows the widest leg's spread as a
  fraction of the structure's price so fill risk is visible rather than buried.
- **Calendar metrics are indicative.** They are evaluated at front expiry with the back leg
  valued by Black-Scholes at *today's* implied vol — and what the back month's vol actually does
  is the main driver of a calendar's real P&L. Each calendar candidate says this in its notes.
- **`~81% OTM at expiry` is risk-neutral**, derived from the short strike's delta. It is not a
  real-world probability and it embeds no view about drift.

### An empty result is a real answer

If no archetype's conditions are met, or the chain has no liquid strikes to build one, you get
nothing back — deliberately. A forced suggestion in a regime that supports none would be worse
than silence.

## Reading the charts

Every chart is written to `output/`. Colour is consistent throughout: **green = dealer buying / long gamma**, **red = dealer selling / short gamma**.

**`{SYM}_gex_profile.png` — exposure by strike.** The core view. Green bars above spot and red below is the normal long-gamma structure. The dashed line is zero gamma; dotted lines are the walls. Tall isolated bars are strikes with concentrated open interest — those are the levels that actually pin price.

**`{SYM}_vex_profile.png` — vanna by strike.** Where an IV move generates its flow. Concentration in the downside puts is the classic structure.

**`{SYM}_chex_profile.png` — charm by strike.** Where time decay generates flow, usually clustered near the money in the front expiry.

**`{SYM}_gex_heatmap.png` — strike × expiry.** Shows *when* the exposure expires, not just where it sits. A column that dominates the map is the expiration that matters; once it settles, that exposure is gone.

**`{SYM}_charm_decay.png` — the projection.** Top panel is daily flow (faded bars = non-trading days), bottom is cumulative. VIX expiration and OpEx are marked with dashed verticals. A staircase that flattens after OpEx is the flow vacuum, drawn.

**`{SYM}_vanna_scenarios.png` — the IV ladder.** Bars are repriced flow, the dashed line is the linear estimate. Where they separate, the linear approximation is the one to distrust.

**`{SYM}_term_structure.png` — ATM IV by DTE.** Upward slope (contango) is the normal state and the condition under which front IV bleeds lower into expiry — the vanna tailwind. Inversion (backwardation) means front vol is bid and the usual relationship is suspended.

**`{SYM}_payoff_{archetype}.png` — candidate payoff diagram.** P&L at the structure's nearest
expiry, with spot, zero gamma, the walls, the breakevens and each leg's strike overlaid. The
overlay is the point: it shows whether the profitable region sits on the supportive side of the
flow levels, which a bare payoff diagram cannot tell you.

**`{SYM}_level_history.png`** (from `history --chart`) — spot against the migrating zero-gamma level and walls, with net GEX beneath. Watching the flip level move toward or away from spot over a cycle is more informative than any single reading.

---

## Configuration reference

Three layers, highest precedence first: **CLI flags → environment / `.env` → `config.yaml` → built-in defaults.**

Secrets belong in `.env` (gitignored). `config.yaml` is safe to commit.

### Top level

| Key | Default | Meaning |
| --- | --- | --- |
| `watchlist` | `[SPX, SPY, QQQ]` | Underlyings monitored by default |
| `providers` | `[cboe, yfinance]` | Feeds tried in order; first success wins. **Never merged** |
| `fixture_path` | `null` | Chain file/directory for the offline `fixture` provider |
| `store_path` | `data/dealerflow.db` | SQLite snapshot store |
| `parquet_dir` | `data/parquet` | Optional columnar mirror; `null` disables |
| `retain_snapshot_days` | `400` | Used by `prune` |
| `alerts_file` | `alerts.yaml` | Missing file = alerting disabled |
| `notifiers` | `[console]` | `console`, `file`, `discord`, `slack`, `email` |
| `alert_log_file` | `output/alerts.jsonl` | Audit trail for the `file` notifier |
| `log_level` | `INFO` | `DEBUG`/`INFO`/`WARNING`/`ERROR` |
| `log_format` | `console` | `console` (human) or `json` (structured) |
| `log_file` | `null` | Optional JSON-lines log file |

### `market:` — pricing assumptions

| Key | Default | Meaning |
| --- | --- | --- |
| `risk_free_rate` | `0.04` | Continuous rate as a **decimal**. Sets the forward, and therefore exactly where vanna changes sign |
| `dividend_yield` | `0.013` | Continuous yield. ~1.3% for SPX/SPY, ~0.6% for QQQ. Leaving it at 0 biases call deltas up |
| `contract_multiplier` | `100` | Shares per contract |
| `max_dte` | `60` | Ignore expiries beyond this. Keeps slow LEAPS delta from swamping front-cycle flow. `null` = whole curve |
| `strike_window` | `0.25` | Keep strikes within ±25% of spot. `null` disables |
| `min_open_interest` | `0` | Drop contracts at or below this OI |
| `dealer_convention` | `standard` | `standard` = dealers long calls / short puts. `inverted` flips it — see below |

Rates are sanity-checked: a value outside `[-0.05, 0.25]` is rejected, because the most common configuration mistake is entering `4` instead of `0.04`.

### `watch:` — scheduling

| Key | Default | Meaning |
| --- | --- | --- |
| `interval_minutes` | `60` | Between snapshots. Below 15 only makes sense with a real-time feed |
| `market_hours_only` | `true` | Skip ticks outside 09:30–16:00 ET |
| `snapshot_at_open` | `true` | Extra snapshot after the open, where charm re-hedging concentrates |
| `snapshot_at_close` | `true` | Extra snapshot near the close |
| `open_offset_minutes` | `10` | Minutes after 09:30 ET |
| `close_offset_minutes` | `10` | Minutes before 16:00 ET |
| `run_immediately` | `true` | Snapshot on startup rather than waiting for the first tick |

### `output:`

| Key | Default | Meaning |
| --- | --- | --- |
| `directory` | `output` | Charts and reports |
| `chart_dpi` | `140` | Raster DPI |
| `chart_style` | `dark` | `dark` or `light` |
| `write_charts` | `true` | Render charts on analyze/watch runs |

### Environment variables

Any key, with the `DEALERFLOW_` prefix and `__` for nesting. Comma-separated lists are accepted:

```bash
DEALERFLOW_WATCHLIST=SPX,SPY
DEALERFLOW_MARKET__RISK_FREE_RATE=0.045
DEALERFLOW_WATCH__INTERVAL_MINUTES=30
DEALERFLOW_TRADIER_TOKEN=...
DEALERFLOW_DISCORD_WEBHOOK_URL=...
```

### The dealer convention — the assumption that matters most

Dealer positioning is **not observable** from public data. Everything here rests on a convention: dealers are net long calls and net short puts, because customers structurally buy downside protection and sell upside calls. Under that assumption, positive net GEX means a vol-suppressing regime.

This is the market-standard assumption and it is usually right in direction. But it is an assumption, it is printed in every report, and you can stress-test it:

```bash
DEALERFLOW_MARKET__DEALER_CONVENTION=inverted dealerflow analyze SPX
```

If your conclusion survives inverting the convention, it rests on something else. If it flips completely, you have learned exactly how much of your read is assumption.

---

## Alerting

Rules are declarative YAML — adding a condition never requires writing Python. Copy `alerts.example.yaml` to `alerts.yaml` and validate with `dealerflow check-rules`.

```yaml
rules:
  - name: zero_gamma_crossed
    kind: zero_gamma_cross
    severity: critical
    cooldown_minutes: 120
    message: "{underlying} crossed zero gamma at {level:,.0f} — {direction}"

  - name: net_vanna_flipped_sign
    kind: metric_sign_change
    metric: net_vex
    severity: critical

  - name: approaching_call_wall
    kind: near_level
    level: call_wall
    within_pct: 0.4
    symbols: [SPX, SPY]

  - name: post_opex_flow_vacuum
    kind: cycle
    phase: post_opex
    severity: warning
    cooldown_minutes: 1440
```

### Rule kinds

| Kind | Fires when | Parameters |
| --- | --- | --- |
| `metric_threshold` | A metric crosses a value | `metric`, `op` (`lt`/`lte`/`gt`/`gte`/`eq`/`ne`), `value` |
| `metric_sign_change` | A metric changes sign vs. the previous snapshot | `metric` |
| `metric_change_pct` | A metric moves more than N% | `metric`, `change_pct` |
| `zero_gamma_cross` | Spot crosses the zero-gamma level | — |
| `near_level` | Spot is within N% of a structural level | `level`, `within_pct` |
| `regime_change` | The classified regime changed | — |
| `cycle` | Cycle phase matches, or an event is near | `phase`, or `days_to` + `within_days` |
| `term_structure` | Term structure shape matches | `shape` |

Any metric from `AnalysisResult.metrics()` is usable: `net_gex`, `net_vex`, `net_chex`, `net_dex`, `gamma_balance`, `vanna_balance`, `zero_gamma`, `call_wall`, `put_wall`, `spot`, `front_atm_iv`, `term_slope`, `vix_spot`, `charm_flow_horizon`, `conviction`, `days_to_vix_expiry`, `days_to_opex`.

Every rule also takes `severity` (`info`/`warning`/`critical`), `enabled`, `symbols`, `cooldown_minutes`, and a `message` template.

**Cooldowns are persisted in the database**, so restarting `watch` does not unleash a burst of duplicate alerts.

### Delivery

Set `notifiers` and put credentials in `.env`:

```bash
DEALERFLOW_DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/...
DEALERFLOW_SLACK_WEBHOOK_URL=https://hooks.slack.com/services/...
DEALERFLOW_SMTP_HOST=smtp.gmail.com          # use an App Password, not your account password
DEALERFLOW_EMAIL_FROM=you@example.com
DEALERFLOW_EMAIL_TO=you@example.com
```

A misconfigured notifier is skipped with a warning rather than crashing the run, and a delivery failure never stops a monitoring tick.

---

## Continuous monitoring

```bash
dealerflow watch
```

The loop takes a snapshot every `interval_minutes` during market hours, plus dedicated snapshots near the open and close (the two moments charm-driven re-hedging concentrates). Each tick stores the chain, computes analytics, evaluates alert rules, and refreshes the charts. `Ctrl-C` shuts down cleanly.

It is built to survive: a provider outage, a malformed chain, or a dead webhook logs an error and the loop continues. A monitor that exits at 10:15 and is discovered at 16:00 is worse than one that logs three failures.

### Running it under cron instead

```cron
# Every 30 minutes during market hours, Mon–Fri
*/30 13-21 * * 1-5  cd /path/to/dealerflow && .venv/bin/dealerflow watch --once >> output/cron.log 2>&1
```

(13–21 UTC ≈ 09:00–17:00 ET; adjust for DST or use `TZ=America/New_York` in your crontab.)

### As a systemd service

```ini
[Unit]
Description=dealerflow monitor
After=network-online.target

[Service]
Type=simple
WorkingDirectory=/home/you/dealerflow
ExecStart=/home/you/dealerflow/.venv/bin/dealerflow watch --log-format json
Restart=on-failure
RestartSec=60

[Install]
WantedBy=default.target
```

---

## Data sources

| Provider | Cost | Latency | Notes |
| --- | --- | --- | --- |
| **cboe** *(default)* | Free, no key | ~15 min delayed | Real open interest and IV straight from the exchange CDN |
| **yfinance** | Free | Delayed | Fallback. Thinner IV, one HTTP request per expiry |
| **tradier** | Brokerage account | Real-time | Set `DEALERFLOW_TRADIER_TOKEN` |
| **polygon** | Paid | Real-time | Set `DEALERFLOW_POLYGON_KEY`. Greeks and OI are gated by plan tier |
| **fixture** | — | — | Offline replay from a saved chain |

### What you must know about the data

**Open interest is a prior-session number.** Every exchange publishes official OI once daily, for the previous session. Intraday, you are pairing yesterday's positioning with today's spot and IV. That is correct practice — every vendor does it — but it means today's positioning changes are invisible until tomorrow.

**Delayed quotes are fine for this, mostly.** A 15-minute delay is immaterial for regime and cycle analysis. It is *not* fine for 0DTE intraday trading; use a real-time provider if that is your use case.

**IV is never imputed.** Rows without a usable implied volatility are dropped and counted in the row accounting. Substituting a "reasonable" IV would silently corrupt every aggregate downstream.

**Chains are never merged across providers.** CBOE's open interest and yfinance's open interest are independent observations of different books at different times; summing or averaging them produces a number describing no real position. Providers are tried in order and the first success wins *whole*, and every snapshot records which feed it came from.

---

## Using it as a library

```python
from dealerflow import analyze

result = analyze("SPX")

print(result.headline())
print(result.regime.narrative())

# Exposure profiles as DataFrames
result.report.by_strike[["gex", "vex", "chex"]]
result.report.by_expiry
result.report.grid("gex")                 # strike × expiry matrix

# Structural levels
result.levels.zero_gamma, result.levels.call_wall, result.levels.put_wall

# Projections
result.charm.frame                        # day-by-day flow
result.vanna.frame                        # IV shock ladder
result.vanna.flow_at(-2.5)                # interpolated

# Cycle position
result.regime.cycle.phase                 # e.g. "pre_vixpiration"
result.regime.cycle.in_flow_vacuum
```

Pure, I/O-free analysis of a stored or synthetic chain:

```python
from dealerflow import SnapshotStore, analyze_snapshot, load_settings

settings = load_settings()
store = SnapshotStore(settings.store_path)

snapshot_id = store.latest_snapshot_id("SPX")
snapshot = store.load_snapshot(snapshot_id)
replayed = analyze_snapshot(snapshot, settings)     # identical numbers, no network
```

Candidate structures:

```python
from dealerflow import analyze, recommend_strategies, StrategyConfig

result = analyze("SPX")
config = StrategyConfig(target_dte=30, wing_width_pct=0.02)

for candidate in recommend_strategies(result, config=config):
    print(candidate.name, candidate.alignment, candidate.capital_at_risk)
    print(candidate.thesis)
    for trigger in candidate.invalidation:
        print("  void if:", trigger)

# Payoff at any spot level, in dollars per structure
import numpy as np
from dealerflow import payoff_curve
payoff_curve(candidate, np.array([7600.0, 7800.0, 8000.0]))
```

Note: calendars need a back month, so widen the chain horizon first —
`settings.market.max_dte = config.required_chain_days()`. The CLI does this automatically.

Calendar arithmetic with no market data at all:

```python
import datetime as dt
from dealerflow import cycle_context, next_vix_expiry, expiration_calendar

ctx = cycle_context(dt.date(2026, 8, 15))
ctx.phase                        # 'pre_vixpiration'
ctx.days_to_vix, ctx.days_to_opex
print(ctx.narrative())

next_vix_expiry(dt.date(2026, 8, 15)).date        # datetime.date(2026, 8, 19)
expiration_calendar(dt.date(2026, 8, 1), dt.date(2026, 12, 31))
```

Greeks directly, vectorised over numpy arrays:

```python
import numpy as np
from dealerflow import bs_vanna, bs_charm

strikes = np.linspace(7000, 8500, 50)
bs_vanna(7785.0, strikes, 0.0192, 0.14, 0.042, 0.013)          # per 1.00 of vol
bs_charm(7785.0, strikes, 0.0192, 0.14, 0.042, 0.013, "P") / 365.25   # per day
```

---

## Worked example: the August 2026 VIX expiration

Suppose it is Saturday 15 August 2026. VIX expires Wednesday the 19th, SPX monthly OpEx is Friday the 21st.

```bash
dealerflow calendar
```

> phase: `pre_vixpiration` — 4 calendar days before Aug 19 VIX expiration, 6 before Aug 21 SPX OpEx. Open interest is still concentrated in the expiring cycle, so charm and vanna flow is building rather than fading.

```bash
dealerflow analyze SPX
```

Reading the output above, in order:

1. **Net GEX +$58bn per 1%, spot 1.15% above zero gamma (7,696).** Dealers are long gamma, so hedging is counter-trend and realised volatility should stay suppressed — *while spot holds above 7,696*. That level, not a chart level, is where the character of the tape would change.
2. **Net VEX +$19.75bn per vol point.** A 2-point IV decline mechanically forces roughly $38bn of dealer buying. With the term structure in contango (+1.16 vol points front-to-second), front IV is *expected* to bleed lower into expiry — which is the condition that activates this. Both halves have to be true for the tailwind to exist.
3. **Charm: +$58bn of cumulative buying over 10 days**, front-loaded at ~$9bn/day and decaying to ~$4.5bn. Roughly 2.5% of the book's gross delta, generated by nothing but the calendar advancing.
4. **Cycle: inside the expiration window.** Charm is accelerating and the expiring open interest is still on the book, so mechanical flow is near its cycle peak.

Combined read: **supportive flow regime, positive bias, conviction 48%.** Four of five signals supportive, but conviction is under half — the gamma balance is only +0.17, meaning the book is not strongly one-sided.

Then the important part — what to watch for:

```bash
# The flow vacuum on the other side of OpEx
dealerflow calendar --start 2026-08-24
```

> phase: `post_opex` **(flow vacuum)** — 3 days past Aug 21 OpEx. The expiring open interest has settled and left the book, so the mechanical bid it was generating is gone. This is where realised volatility tends to pick up and where a market that had been grinding higher on flow alone becomes vulnerable.

And the two conditions that would invalidate the read before then:

```bash
dealerflow watch SPX --interval 30
```

with rules for `zero_gamma_cross` (regime change), `metric_sign_change` on `net_vex` (the vanna tailwind inverting), and `term_structure` `backwardation` (vol compression off the table).

---

## What this cannot tell you

Read this section before trading anything.

**Dealer positioning is inferred, not observed.** The sign convention is the single largest source of error, it is not verifiable from public data, and inverting it inverts most conclusions. Run `dealer_convention: inverted` occasionally to see how much your read depends on it.

**These are flows, not floors or ceilings.** A supportive flow regime shades the distribution of outcomes; it does not put a floor under the market. A macro shock, a credit event, or one large discretionary seller overrides every number here. Flows are a tailwind or a headwind — never a guarantee.

**Open interest is netted and stale.** You see the net position at each strike as of the prior session's close. You cannot see who holds it, whether it is a spread leg, or what was traded today.

**The projections deliberately hold things fixed.** The charm path assumes spot and IV do not move; the vanna ladder assumes time and spot do not move. Real markets move everything at once, and spot-vol correlation means a vol spike usually arrives *with* a spot decline — which flips the sign of the combined flow. These are decompositions, not forecasts.

**Black-Scholes is a model.** European exercise, log-normal returns, no smile dynamics. Fine for index options; an approximation for American single-stock options.

**A parallel IV shift is not a real vol move.** Skew and term structure both move in reality. The scenario ladder tells you magnitude and sign, not a precise path.

**Levels move.** The zero-gamma level migrates continuously as positioning and IV change. A level computed at 09:45 can be materially different by 15:45, especially with heavy 0DTE volume. Recompute rather than trusting a morning number all day.

**The strategy candidates are expressions, not recommendations.** They are structures whose
payoff shape matches the mechanics — filtered for liquidity and priced at midpoints you may not
fill. Alignment measures consistency with the flow read, not expected profit. Nothing in that
module knows your capital, your existing positions, or your risk tolerance, and it will not size
a trade for you.

**Nothing here is advice.** This is analysis software. It has no opinion about your risk tolerance, position size, or account.

---

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `all providers failed for SPX` | No network, or the CBOE CDN is unreachable. Test with `curl -sI https://cdn.cboe.com/api/global/delayed_quotes/options/_SPX.json`. Try `--provider yfinance` |
| `no contracts survived filtering` | Filters too tight, or the chain has no usable IV. Try `--config` with `max_dte: null` and `strike_window: null`, then read the row accounting |
| Most rows dropped for "no IV" | Normal for deep-ITM strikes (the feed publishes `iv: 0`). If it is >50% of the usable chain, the regime read will say so — check the feed |
| `zero gamma —` (no value) | Net gamma does not change sign within the ±10% search window. A real, informative answer: the book is unambiguously one-sided |
| `vanna flip —` | Same: cumulative vanna does not cross zero nearby |
| `no stored history` | Run `dealerflow snapshot` or `dealerflow analyze` first |
| `need snapshots from two different sessions` | `oi-change` compares sessions, and OI publishes once daily. Wait for tomorrow |
| Numbers look 100× too big or small | Check `dividend_yield` and `risk_free_rate` are **decimals** (`0.04`, not `4`). Values outside `[-0.05, 0.25]` are rejected |
| `dealerflow: command not found` | The venv is not active. `source .venv/bin/activate`, or use `python -m dealerflow` |
| `ModuleNotFoundError: dealerflow` | Not installed. `pip install -e ".[dev]"` from the repo root |
| Charts are empty or missing | Check `output.write_charts` and that `output/` is writable. Charts are non-fatal: a failure logs a warning |
| `store at ... has schema version N` | The database was written by a different build. Move it aside or start fresh |
| Alerts fire repeatedly | Increase `cooldown_minutes`. Cooldowns are per rule per symbol and persist across restarts |
| `strategy` returns "No candidate structures" | No archetype's flow conditions were met, or no liquid strikes. Try `--min-oi 0`, a different `--dte`, or check the regime with `analyze` |
| No calendar among the candidates | Needs a back month ~30 days beyond the front expiry and a real decay differential. The CLI widens `max_dte` automatically; in library use set `market.max_dte = config.required_chain_days()` |
| A candidate shows `max loss UNBOUNDED` | Correct and deliberate — the profile is still descending at the window edge. Not clipped to look finite |
| Web UI charts are blank | Assets not vendored. Run `dealerflow vendor-assets` |
| `refusing to serve on 0.0.0.0 without authentication` | Working as intended. Run `dealerflow hash-password` and set `DEALERFLOW_WEB__PASSWORD_HASH` |
| Web login redirects back to login | `secure_cookies: true` without HTTPS, so the cookie is never sent. Fix TLS or set it false |
| Web pages show "No stored snapshot" | The web app reads the store rather than fetching. Run `dealerflow watch` or click Refresh |
| `pyarrow not installed` in logs | Harmless. The Parquet mirror is optional; SQLite is authoritative. `pip install -e ".[parquet]"` to enable |
| `watch` does nothing | Outside market hours with `market_hours_only: true`. Use `--force` to test |
| Timezone looks wrong | The system tz database may be missing. There is a built-in US/Eastern fallback; verify with `dealerflow calendar` |

Raise the log level for detail:

```bash
dealerflow --log-level DEBUG analyze SPX
```

---

## Development

```bash
make check        # lint + typecheck + test — what CI runs
make test
make lint
make format
make typecheck
make coverage     # HTML report in htmlcov/
```

The test suite is **fully offline**. Every data path runs against committed fixtures, so it passes on weekends, holidays, and aeroplanes — and CI never depends on a live market feed.

What the tests actually pin down:

- Every greek is verified against a **central finite difference of the function it differentiates**, to ~1e-7. That is the only test that catches a wrong derivative; comparing against a second hand-written formula merely checks that two transcriptions of the same algebra agree.
- Unit conventions are re-derived by hand for a single contract and asserted exactly, because a scaling error here does not crash anything — it silently produces plausible numbers that are wrong by 100×.
- Expiration dates are checked against **published exchange calendars**, including the Good Friday roll-back and the 2024-02-14 VIX expiration.
- Charm flow is asserted to stay the same order of magnitude on an expiration day, guarding the settlement-runoff separation.
- Snapshot round-trips must recompute to bit-identical analytics, which is what makes replay trustworthy.

Regenerate the architecture diagram after any structural change:

```bash
python scripts/generate_architecture.py
```

See **[AGENTS.md](AGENTS.md)** for module contracts, sign conventions, extension recipes (adding a provider, an alert kind, a metric), the data-integrity rules, and the definition-of-done checklist.

---

## Project layout

```
dealerflow/
├── src/dealerflow/
│   ├── greeks.py          Analytic Black-Scholes greeks (vanna, charm, ...), vectorised
│   ├── exposure.py        Dealer-signed GEX/VEX/CHEX/DEX — the unit conventions live here
│   ├── levels.py          Zero gamma (by repricing), walls, max pain, magnet
│   ├── flows.py           Charm decay projection, vanna scenario ladder
│   ├── termstructure.py   ATM IV term structure from the chain itself
│   ├── expirations.py     VIX / SPX / quarterly calendar + cycle phase
│   ├── marketcal.py       US market holidays, sessions, timezones
│   ├── regime.py          Five-signal synthesis and narrative
│   ├── strategy.py        Candidate structures, risk arithmetic, regime gating
│   ├── analysis.py        Orchestration: fetch → store → analytics → regime
│   ├── models.py          ChainSnapshot, DealerConvention, validation
│   ├── providers/         cboe, yfinance, tradier, polygon, fixture
│   ├── alerts/            Declarative rules + notifiers
│   ├── store.py           SQLite + optional Parquet snapshot store
│   ├── charts.py          Matplotlib rendering
│   ├── report.py          Markdown / JSON / self-contained HTML
│   ├── watch.py           Scheduled monitoring loop
│   ├── dashboard.py       Optional local read-only web view
│   ├── config.py          Layered, validated settings
│   └── cli.py             Typer CLI
├── docs/                  architecture diagram: .vsdx (Visio) · .svg · .png
├── scripts/
│   └── generate_architecture.py   regenerates all three diagram formats
├── requirements.txt       pinned runtime deps (core + web)
├── requirements-dev.txt   ...plus pytest, ruff, mypy
├── deploy/                nginx config, backup script, deployment env template
├── Dockerfile · compose.yml
├── DEPLOY.md              VPS runbook
├── tests/                 500+ tests, fully offline
├── .vscode/               Interpreter, debug configs, tasks
├── config.example.yaml    Fully commented
├── alerts.example.yaml    Fully commented
└── AGENTS.md              Contracts and conventions for contributors and agents
```

---

## License

MIT. See [LICENSE](LICENSE).

## Acknowledgements

The dealer gamma-exposure framework was popularised by SqueezeMetrics' *Gamma Exposure* white paper. The vanna/charm flow framing — mechanical hedging as a driver of index price action around the expiration cycle — is most closely associated with **Cem Karsan** (Kai Volatility). The implementation here is original.
