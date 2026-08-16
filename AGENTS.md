# AGENTS.md

Working notes for AI coding agents and human contributors. Read this before changing anything.

`README.md` explains what the tool does and how to use it. This file explains **how it is built, what the invariants are, and how to extend it without breaking correctness.**

---

## 1. Orientation: what this codebase is

A local dealer hedging-flow monitor for equity index options. It computes dealer-signed exposures (GEX / VEX / CHEX / DEX) from an option chain, derives structural levels, projects mechanical flows, and monitors them on a schedule.

**The thing that makes this codebase unusual: numerical correctness is the product.** A sign error or a unit-scaling mistake does not crash — it produces plausible-looking numbers that are wrong by 100× or point the wrong way, and a user trades on them. Treat the invariants in §4 as load-bearing.

Everything is deterministic. There is no LLM in the runtime path, no randomness, no hidden state. Given the same snapshot and config, output is bit-identical — that is what makes stored snapshots replayable.

---

## 2. Repository map

```
src/dealerflow/
├── greeks.py          Pure maths. No I/O, no pandas. Vectorised numpy.
├── models.py          ChainSnapshot (the central type), DealerConvention, schema validation.
├── marketcal.py       US market calendar: holidays, sessions, timezones. Dependency-free.
├── expirations.py     VIX / SPX / quarterly expirations, cycle phase classification.
├── exposure.py        Chain → dealer-signed dollar exposures. THE unit conventions live here.
├── levels.py          Zero gamma (by repricing), walls, max pain, front-expiry magnet.
├── flows.py           Charm decay projection, vanna scenario ladder. Both by repricing.
├── termstructure.py   ATM IV per expiry, slope, contango/backwardation.
├── regime.py          Five-signal synthesis → named regime + narrative.
├── strategy.py        Candidate structures: archetype gating, risk arithmetic, alignment.
├── analysis.py        Orchestration. The public API most users touch.
├── providers/
│   ├── base.py        ChainProvider protocol, HTTP retry/backoff, OCC symbol parsing.
│   ├── cboe.py        Default provider. Free, delayed, no key.
│   ├── yfinance_provider.py, tradier.py, polygon.py
│   ├── fixture.py     Offline replay. Used by every test.
│   └── __init__.py    Registry + ordered fallback.
├── store.py           SQLite (authoritative) + optional Parquet mirror.
├── alerts/
│   ├── rules.py       Declarative rule model + evaluators.
│   └── notifiers.py   console / file / discord / slack / email.
├── charts.py          Matplotlib. Headless (Agg). Writes files, returns paths.
├── report.py          Markdown / JSON / self-contained HTML.
├── watch.py           APScheduler monitoring loop.
├── dashboard.py       Legacy read-only view, superseded by web/.
├── web/               Interactive web application (optional `web` extra).
│   ├── app.py         FastAPI factory: middleware, auth posture, error handlers.
│   ├── deps.py        Auth guard, CSRF enforcement, page context. Audit security here.
│   ├── security.py    scrypt hashing, CSRF, rate limiting, CSP headers. Stdlib crypto only.
│   ├── services.py    Store-backed analysis with an LRU cache. THE caching contract.
│   ├── series.py      Analytics -> compact JSON for ECharts. Units live in the payload.
│   ├── events.py      SSE broker + snapshot poller.
│   ├── vendor.py      Downloads front-end assets so the CSP can stay 'self'-only.
│   ├── routes/        pages (HTML), api (JSON), actions (writes), stream (SSE).
│   ├── templates/     Jinja2 + HTMX partials.
│   └── static/        app.css, app.js, vendor/ (gitignored, built by vendor-assets).
├── config.py          Layered pydantic-settings config.
└── cli.py             Typer CLI. Thin — all logic lives in the modules above.

scripts/
└── generate_architecture.py   Diagram model -> .vsdx / .svg / .png. The node and edge
                               lists ARE the architecture documentation; regenerate after
                               any structural change (`make diagram`).

docs/architecture.{vsdx,svg,png}   Generated. Do not hand-edit — edit the script.
requirements.txt / requirements-dev.txt   Pinned lock for pip workflows and Docker.
                               pyproject.toml stays authoritative for version RANGES.
```

### Dependency direction

Strictly one-way. **Never introduce a cycle.**

```
greeks ← exposure ← levels/flows ← regime ← analysis ← cli/watch/dashboard
models ←─────────────┘                        ↑
marketcal ← expirations ──────────────────────┘
providers → models          store → models          charts/report/strategy → analysis
web → analysis + strategy + store   (never the reverse)
```

`strategy.py` sits *above* `analysis.py`: it consumes a finished `AnalysisResult` and never
recomputes exposures. `charts.plot_strategy_payoff` imports from `strategy` lazily, inside the
function, to keep `charts` importable without it.

`greeks.py` imports nothing from this package. `models.py` imports only `errors` and `marketcal`. If you find yourself wanting `exposure.py` to import from `analysis.py`, the logic belongs somewhere else.

---

## 3. Module contracts

Signatures you can rely on and should not break without a version bump.

### `greeks.py`

```python
bs_delta(spot, strike, tte, sigma, rate=0.0, div_yield=0.0, option_type="C") -> NDArray
bs_gamma(spot, strike, tte, sigma, rate=0.0, div_yield=0.0) -> NDArray
bs_vega (spot, strike, tte, sigma, rate=0.0, div_yield=0.0) -> NDArray
bs_vanna(spot, strike, tte, sigma, rate=0.0, div_yield=0.0) -> NDArray
bs_charm(spot, strike, tte, sigma, rate=0.0, div_yield=0.0, option_type="C") -> NDArray
bs_theta(spot, strike, tte, sigma, rate=0.0, div_yield=0.0, option_type="C") -> NDArray
bs_price(spot, strike, tte, sigma, rate=0.0, div_yield=0.0, option_type="C") -> NDArray
bs_greeks(...) -> Dict[str, NDArray]      # all six in one pass
```

- All accept scalars or arrays and broadcast.
- `tte` is a **year fraction** on a 365.25 basis. `sigma` is a **decimal** (0.14, never 14).
- **Degenerate inputs return 0.0, never NaN** (`tte<=0`, `sigma<=0`, `spot<=0`, `strike<=0`, NaN inputs). `bs_delta` returns terminal delta (±1/0) and `bs_price` returns intrinsic. This is load-bearing: aggregates sum tens of thousands of contracts and one NaN would silently poison an entire exposure figure.

### `models.py`

```python
@dataclass(frozen=True)
class ChainSnapshot:
    underlying: str; spot: float; as_of: datetime; source: str
    contracts: pd.DataFrame; meta: Dict[str, Any]

    expiries -> List[date];  total_open_interest -> float
    trade_date() -> date                     # US/Eastern session date
    dte(expiry, basis=365.25) -> float       # from as_of, floored positive
    filter(expiries=, max_dte=, min_dte=, strike_window=, min_open_interest=) -> ChainSnapshot
    describe() -> Dict[str, Any]             # JSON-safe

validate_contracts(df, strict=True) -> pd.DataFrame
```

Contract frame schema (`CONTRACT_COLUMNS`): `contract_symbol, expiry (datetime.date), strike, opt_type ("C"/"P"), open_interest, volume, iv (decimal), bid, ask, last, vendor_delta, vendor_gamma`.

`ChainSnapshot` is **immutable and validated at construction**. `filter()` returns a new snapshot. Downstream code may assume the schema without defensive checks. Constructing one with an empty frame raises `EmptyChainError` — note that `dataclasses.replace` re-runs validation.

### `exposure.py`

```python
compute_exposures(snapshot, *, config=None, convention=STANDARD_CONVENTION) -> ExposureReport
hedge_flow(exposure: float, factor_move: float) -> float     # = -exposure * factor_move
```

`ExposureReport` carries `contracts` (per-contract frame with greeks + exposures), `by_strike`, `by_expiry`, `totals`, `gross`, `excluded`, plus `gamma_balance`, `vanna_balance`, `grid(metric)`, `summary()`.

Pure function. No I/O. Same inputs → identical outputs.

### `levels.py` / `flows.py` / `termstructure.py`

```python
compute_levels(report, *, search_window=0.10, ladder_steps=201) -> KeyLevels
zero_gamma_level(report, *, search_window, ladder_steps) -> Optional[float]

project_charm_decay(snapshot, report, *, horizon_days=10, trading_days_only=False) -> CharmProjection
vanna_scenarios(snapshot, report, *, shifts=(...), average_daily_volume_usd=None) -> VannaScenarios

compute_term_structure(snapshot, *, strikes_each_side=1, max_dte=120, min_quotes=2,
                       vix_spot=None) -> TermStructure
```

Returning `Optional[float]` is meaningful: `None` means "net gamma does not change sign in the window", which is a real and informative answer. **Never substitute a fallback guess for it.**

### `analysis.py` — the public API

```python
analyze(underlying, settings=None, *, provider=None, store=None, persist=True,
        charm_horizon_days=10, fetch_vix=True) -> AnalysisResult      # fetches + stores
analyze_snapshot(snapshot, settings=None, *, ...) -> AnalysisResult   # pure, no I/O
fetch_snapshot(underlying, settings=None, *, provider=None) -> ChainSnapshot
```

`AnalysisResult` exposes `.snapshot .report .levels .term .charm .vanna .regime`, plus `summary()` (JSON-safe, nested), `metrics()` (flat scalars for the store and alerts), `headline()` (one line).

`analyze_snapshot` is the pure core — use it for replay and in tests. `analyze` is the I/O wrapper.

### `strategy.py`

```python
recommend_strategies(result, *, config=None, max_candidates=4) -> List[StrategyCandidate]
payoff_curve(candidate, spots, *, evaluate_at=None, rate=, div_yield=, as_of=) -> NDArray
ARCHETYPES: Dict[str, Callable[[AnalysisResult, FlowState, _ChainView, StrategyConfig],
                               Optional[StrategyCandidate]]]
```

`StrategyCandidate` carries `legs`, `net_price` (positive = debit), `max_profit`, `max_loss`,
`capital_at_risk`, `breakevens`, `structure_greeks`, `alignment`, `thesis`, `supports`, `risks`,
`invalidation`, `management`, `spread_cost_pct`, `unbounded_loss`, `notes`, plus `summary()`.

Pure function of the result. No I/O, no network, no store.

### `store.py`

```python
SnapshotStore(path, *, parquet_dir=None)
  save_snapshot(snapshot, *, mirror_parquet=True) -> int        # idempotent
  load_snapshot(snapshot_id) -> ChainSnapshot
  save_metrics(snapshot_id, metrics: Dict[str, Any]) -> None    # upsert
  latest_snapshot_id(underlying, *, source=, before=, on_date=) -> Optional[int]
  metric_history(underlying, names, *, limit=500, source=None) -> pd.DataFrame
  open_interest_change(underlying, *, source=None) -> pd.DataFrame
  record_alert(...) -> int;  last_alert_time(underlying, rule) -> Optional[datetime]
  prune(retain_days) -> int;  stats() -> Dict[str, Any]
```

---

## 4. Invariants — do not break these

These are enforced by tests. If a change makes one of these tests fail, the change is wrong, not the test.

### 4.1 Unit conventions

| Metric | Formula | Unit |
| --- | --- | --- |
| `DEX` | `Δ · OI · mult · S` | $ of dealer delta |
| `GEX` | `Γ · OI · mult · S² · 0.01` | $ delta per **1% spot move** |
| `VEX` | `vanna · OI · mult · S · 0.01` | $ delta per **1 vol point** |
| `CHEX` | `charm · OI · mult · S / 365.25` | $ delta per **calendar day** |

The `0.01` in GEX rescales from a $1 move to a 1% move. The `0.01` in VEX converts vanna (per 1.00 of vol) to per vol point. The `/365.25` converts charm (per year) to per day. **Each of these is separately unit-tested by re-deriving one contract by hand.** Do not "simplify" them.

### 4.2 Sign conventions

- `charm` = `∂Δ/∂t` = `−∂Δ/∂T`. Delta drift as calendar time *passes*. An OTM call has positive delta and negative charm.
- `vanna` = `∂Δ/∂σ`, per 1.00 of vol, **identical for calls and puts** (put-call parity). It has no `option_type` parameter and must not gain one.
- Dealer sign: `+1` calls, `−1` puts by default (`STANDARD_CONVENTION`).
- **Hedge flow is the negative of the delta change**: `flow = −exposure × factor_move`. Implemented once, in `hedge_flow()`. Do not re-derive it inline.
- Under the standard convention, net DEX equals gross DEX (long calls and short puts both give positive dealer delta). This is correct and surprising; there is a test pinning it so nobody "fixes" it.

### 4.3 Data integrity

1. **Never impute implied volatility.** Rows with `iv <= 0` are dropped and counted in `excluded["dropped_no_iv"]`. Filling in a "reasonable" IV corrupts every aggregate downstream and is invisible in the output.
2. **Never merge chains across providers.** Two feeds' open interest are independent observations of different books. Providers are tried in order; the first success wins *whole*. Every snapshot records `source`, and `open_interest_change` refuses cross-source comparison.
3. **Never mutate a snapshot.** `ChainSnapshot` is frozen. Analytics return new frames.
4. **Always exclude expired contracts.** Feeds keep publishing settled expiries with stale greeks. `compute_exposures` drops them unconditionally — *not* gated on `max_dte`, so disabling the DTE window cannot re-admit them.
5. **Charm flow excludes settlement runoff.** An expiring ITM contract's delta collapsing from ±1 to 0 is a settlement mechanic, not decay. It is reported in its own column (`settlement_delta_runoff`). Summing the two makes expiration days appear to have ~100× the real charm flow.
6. **Snapshot saves are idempotent** on `(underlying, source, as_of)`. A delayed feed republishes the same timestamp for up to 15 minutes; without idempotency a 5-minute watch interval would triple-count.
7. **Always surface the sign-convention assumption.** It appears in `ExposureReport.summary()`, every regime read's notes, and every report. Do not remove it.

### 4.4 Strategy safety (`strategy.py`)

These exist because a wrong number here costs the user money, not just credibility.

1. **`max_loss = None` means unbounded, and must never be clipped.** `_risk_from_curve` detects a
   payoff still descending at the window edge and returns `None` rather than the window-edge
   value. Reporting a finite max loss for a naked short is the most dangerous possible bug in
   this codebase. Same for `max_profit = None` on an unbounded upside.
2. **Failing a required flow condition discards an archetype entirely.** Premium selling must not
   appear in a short-gamma book or a post-OpEx flow vacuum — not ranked lower, *absent*. Tested
   by inverting the dealer convention and by reclassifying to a post-OpEx date.
3. **`capital_at_risk` for a credit spread is width minus credit**, never the credit. Asserted.
4. **No position sizing, ever.** No contract counts, no account percentages, no Kelly. There is a
   CLI test asserting those strings never appear in the output. If a future archetype needs
   sizing to be meaningful, it does not belong here.
5. **Every candidate must carry `risks`, `invalidation`, and `management`.** A structure proposed
   without its own caveats is a defect; there is a test asserting all three are non-empty.
6. **Legs come from the real chain**, priced at real bid/ask midpoints, and must clear the
   liquidity and spread-width gates. Never synthesise a strike or a price.
7. **Structure greeks are reported in trader units** (`vega_per_vol_pt`, `theta_per_day`,
   `delta_shares`), matching `exposure.py`'s discipline. Raw per-share greeks × 100 are
   unreadable and invite misinterpretation by orders of magnitude.
8. **An empty candidate list is a valid answer.** Never force a suggestion.

### 4.5 Web layer (`web/`)

1. **Pages read the store; they never fetch.** Fetching is 1.34 s and 13 MB; the analytics are
   0.49 s. A page load that fetched would make the server an abusive scraper under light use.
   Only `actions.refresh` touches a provider, and it is rate limited per symbol.
2. **No password ⇒ loopback only.** `build_app` raises if `host` is non-loopback without a
   password hash. This is the guardrail against the most likely deployment mistake; do not
   downgrade it to a warning.
3. **Every state-changing route requires session + CSRF.** Both are router-level dependencies so
   a new route cannot silently omit them.
4. **Client-supplied market assumptions are validated server-side** through `MarketConfig`. They
   change every number on the page; an unvalidated rate would silently produce exposures wrong by
   orders of magnitude.
5. **The disclosures must survive the port.** The strategy page and API must always carry the
   disclaimer, `risks`, and `invalidation`; the symbol page must always show row accounting; the
   footer must always state the sign convention. Tested — a UI that shows only the pretty numbers
   is a regression, not a redesign.
6. **The CSP forbids remote scripts.** That is why assets are vendored. Do not add a CDN origin.
7. **Units travel with the data.** Every series payload carries a `unit` string. GEX per 1% move,
   VEX per vol point and CHEX per day look interchangeable and are not.
8. **Blocking work goes through `run_in_threadpool`.** A 0.49 s synchronous analysis on the event
   loop stalls every concurrent request including the SSE heartbeat.
9. **One uvicorn worker.** The refresh rate limiter is in-process; N workers means N times the
   upstream traffic.

### 4.6 Robustness

- Greeks return `0.0`, never `NaN`, on degenerate input.
- A provider failure falls back; an **auth** failure does not (a wrong API key must be loud, not silently replaced by free delayed data).
- A notifier failure never stops a monitoring tick. A chart failure never fails an analysis.
- The `watch` loop survives any single-tick exception and continues.
- One failing archetype must not sink the rest of the candidate list (tested via monkeypatch).
- Alert cooldowns are read from the store, not held in memory, so a restart does not produce a burst of duplicates.

---

## 5. Extension recipes

### Add a data provider

1. Create `src/dealerflow/providers/myfeed.py`. Subclass `HttpProviderBase` for HTTP plumbing (retry, backoff, error translation) or implement the `ChainProvider` protocol directly.
2. Implement `fetch_chain(underlying) -> ChainSnapshot`:
   - Build a raw frame with at least `expiry, strike, opt_type, open_interest, iv`.
   - Pass it through `validate_contracts(frame, strict=False)`.
   - Set `source=self.name` and a timezone-aware `as_of` (prefer the feed's own timestamp).
   - Put anything diagnostic in `meta`.
   - Raise `SymbolNotFoundError` / `EmptyChainError` / `ProviderAuthError` / `ProviderUnavailableError` appropriately — the fallback logic keys off these types.
3. Register a lazy factory in `PROVIDER_FACTORIES` in `providers/__init__.py` (lazy so optional deps are only imported on use).
4. Add credentials to `Settings` and to `provider_kwargs()` in `config.py`; document them in `.env.example`.
5. Add a **recorded** response fixture in `tests/fixtures/` and a parser test. No live network in tests.
6. Document it in the README's data-source table with cost/latency/caveats.

Do not touch any analytics module.

### Add an alert rule kind

1. Write `_eval_myrule(rule: AlertRule, ctx: RuleContext) -> Optional[Dict[str, Any]]` in `alerts/rules.py`. Return `None` for "did not fire", or a payload dict of template fields.
2. Register it in `RULE_KINDS` and add a default message to `_DEFAULT_MESSAGES`.
3. Add any new parameters as optional fields on `AlertRule`; raise `ConfigError` naming the rule if a required one is missing.
4. Document the kind in the module docstring **and** the README table.
5. Add it to `alerts.example.yaml` if it is broadly useful — the example file is validated by a test.

### Add a strategy archetype

1. Write `_my_archetype(result, state, view, config) -> Optional[StrategyCandidate]` in
   `strategy.py`.
2. **Gate first.** Return `None` immediately if the flow conditions the structure needs are
   absent. Be strict: it is far better to propose nothing than to propose a short-premium
   structure into a short-gamma book.
3. Build legs via `view.nearest(...)` and `view.leg(...)` so strikes and prices come from the
   real chain and pass the liquidity gates.
4. Finish with `_assemble(...)`, which prices the structure, derives risk metrics from the payoff
   curve, applies the spread-width gate, and computes structure greeks. Supply `thesis`,
   `supports` (use `_supports(state, [...])`), `risks`, `invalidation` (start from
   `_invalidation_common(state)`), and `management` — all four are mandatory.
5. Set `direction` correctly (`bullish` / `bearish` / `neutral` / `long_vol`); the counter-flow
   discount in `recommend_strategies` depends on it.
6. Register it in `ARCHETYPES`.
7. Add tests: a gating test proving it does **not** appear in the wrong regime, and a risk-metric
   test if its payoff shape is new (especially if it can be unbounded).
8. Document it in the README's archetype table.

### Add a web page or endpoint

1. JSON goes in `routes/api.py`, HTML in `routes/pages.py`, writes in `routes/actions.py`. The
   routers already declare `require_session` (and `require_csrf` for actions) — keep it that way
   rather than adding per-route guards that are easy to forget.
2. Read data through `AnalysisService`, never by calling `fetch_snapshot` from a route.
3. Chart data belongs in `series.py` as a builder returning plain JSON-safe dicts **including a
   `unit` string**, so it is testable without HTTP.
4. Validate every query parameter with `Query(..., ge=, le=)`. Reject rather than clamp.
5. Add a test in `tests/test_web.py`: at minimum the happy path, a rejected bad input, and — for
   anything rendering strategy output — that the disclaimer and risks are present.

### Add a metric

1. Add it to `AnalysisResult.metrics()` in `analysis.py`, as a flat scalar (int/float/str/bool/None only).
2. It is automatically persisted (the `metrics` table is tall — no migration needed), automatically available to `metric_threshold` / `metric_sign_change` / `metric_change_pct` rules, and automatically queryable via `metric_history`.
3. Add it to the README's usable-metrics list.

### Add a chart

1. Write `plot_x(result, *, out_dir, theme, dpi, filename=None) -> Optional[Path]` in `charts.py`.
2. Use `_theme()` and `_save()`. Keep the colour semantics: green = buying / long gamma, red = selling / short gamma.
3. Label axes **with units**. An unlabelled "58,365" is worse than useless.
4. Return `None` when the input data is absent rather than raising — charts are cosmetic.
5. Add it to `render_all()` if it belongs in the default set, and to the README's chart-reading section.

### Change the maths

Read §4.1 and §4.2 first. Then:

1. Add a finite-difference verification test **before** changing the implementation.
2. Keep the unit-convention tests passing without loosening tolerances. If a tolerance genuinely cannot be met, document *why* at the assertion (see `_fd_rel` in `tests/test_greeks.py` for the pattern) rather than silently widening it.
3. Re-run the vendor cross-check tests (`TestSanityAgainstVendorGreeks`) — they catch IV-scaling and day-count mistakes.

---

## 6. Commands

```bash
make check           # lint + typecheck + test — run before declaring done
make test            # pytest -q
make lint            # ruff check src tests
make format          # ruff format + --fix
make typecheck       # mypy (strict)
make coverage        # HTML report in htmlcov/

pytest tests/test_greeks.py -v            # one module
pytest -k "charm" -v                      # by keyword
pytest -m "not network"                   # skip network-marked tests (CI default)
```

Offline development and debugging, no network needed:

```bash
DEALERFLOW_FIXTURE_PATH=tests/fixtures/cboe_spy.json \
DEALERFLOW_MARKET__MAX_DTE=null \
  dealerflow analyze SPY --provider fixture --no-charts
```

Or use the VS Code launch configuration *analyze SPX (offline fixture)*.

---

## 7. Code style

- **Python 3.9 floor.** `from __future__ import annotations` in every module, but keep `typing.Optional/Dict/List` rather than `X | None` / `dict[...]` — pydantic evaluates annotations at *runtime* to build validators, and the 3.10 syntax raises `TypeError` on 3.9 regardless of the future import. Ruff's `UP006/UP007/UP035/UP045` are disabled for this reason, documented in `pyproject.toml`.
- **Full type hints.** `mypy` runs in strict mode and must stay clean. Prefer a narrow helper over a broad `# type: ignore`; when an ignore is unavoidable (third-party stub quirks), add a specific error code and a comment saying why.
- **Line length 100.** `ruff format` is authoritative.
- **Docstrings explain *why*.** The formula is visible in the code; the reasoning is not. Document the convention, the assumption, and the failure mode. Every non-obvious numerical choice gets a sentence explaining the trade-off.
- **Comments earn their place** by explaining a decision, a subtlety, or a trap — not by restating the line below.
- **Errors:** raise from the `DealerflowError` hierarchy in `errors.py`. The CLI maps these to clean one-line messages and exit code 1. Never let an expected failure surface as a traceback.
- **Logging:** `get_logger(__name__)` in modules. Never configure handlers outside `configure_logging()` (called once, from the CLI) — importing this package must not hijack a host application's logging.
- **Frozen dataclasses** for results, **pydantic** for config and rules (validation at the boundary), **plain pandas** for bulk numeric data.

---

## 8. Testing expectations

400+ tests, **fully offline**. Live-network tests must be marked `@pytest.mark.network` and are deselected in CI.

Fixtures (`tests/conftest.py`):

- `spy_snapshot` — a real, trimmed CBOE payload (324 contracts, 3 front expiries). Exercises the production parser against real messiness: `iv: 0` rows, zero-OI contracts, an already-expired expiry, CBOE's US/Eastern timestamp format.
- `sample_snapshot` — 20 synthetic contracts, round numbers, for exact expected values.
- `settings` — everything pointed at `tmp_path`, no alerting.
- `exposure_config` — permissive filters so fixtures are not filtered away.

What a change must not do:

- Loosen a finite-difference tolerance without documenting the numerical reason at the assertion.
- Make a test pass by weakening the assertion when the code is wrong. Three bugs found during initial development (expired contracts in the aggregate, settlement runoff counted as charm, skew-biased ATM IV) all first appeared as "failing tests" that were actually correct.
- Introduce network access into the default suite.

---

## 9. Definition of done

Before declaring any change complete:

- [ ] `make check` passes (ruff clean, mypy strict clean, all tests green).
- [ ] New behaviour has tests. New maths has a finite-difference or hand-derived test.
- [ ] Unit conventions and sign conventions unchanged, or the change is deliberate, documented, and reflected in §4.
- [ ] Docstrings explain *why*, not just what. Any new assumption is stated.
- [ ] User-facing changes are in `README.md` (commands, config table, chart guide, troubleshooting as applicable).
- [ ] Contract or convention changes are in this file.
- [ ] New config keys are in `config.example.yaml` with a comment, and in the README's configuration table.
- [ ] Structural changes (a new module, a changed data path) are reflected in
      `scripts/generate_architecture.py` and the diagram regenerated with `make diagram`.
- [ ] A new runtime dependency is added to `pyproject.toml` **and** pinned in
      `requirements.txt`; a new dev tool goes in `requirements-dev.txt`.
- [ ] New secrets are in `.env.example`, never in `config.example.yaml`.
- [ ] Ran it against live data at least once (`dealerflow analyze SPX`, and `dealerflow strategy SPX` if strategy code changed) and sanity-checked the magnitudes.
- [ ] Nothing added to the default dependency set unless genuinely required — optional features go in extras and degrade gracefully when absent.

---

## 10. Things that look like bugs but are not

Check here before "fixing" any of these.

| Observation | Explanation |
| --- | --- |
| Net DEX equals gross DEX exactly | Correct under the standard convention: long calls (Δ>0) and short puts (Δ<0 × −1) both give positive dealer delta. Test pins it. |
| `zero_gamma` is `None` | Net gamma does not change sign within the search window. A real answer about a one-sided book, not a failure. |
| `vanna_flip` is `None` | Same, for cumulative vanna. Common when the book is one-signed nearby. |
| Charm flow is much smaller than `−CHEX × days` over a long horizon | Expected. CHEX is a first-order snapshot; the projection reprices and lets contracts expire out of the book. The divergence is the information. |
| Huge `settlement_delta_runoff` on one row | Contracts expired between that measurement point and the previous one. Deliberately separated from charm — see §4.3.5. |
| Settlement runoff appears one row *after* the expiration date | Correct: each row measures the interval since the previous reading, and contracts expiring at 16:00 on day *N* are gone by day *N+1*'s reading. |
| Gamma peaks slightly *above* spot | Gamma peaks near the ATM-**forward**, not spot. With r > q the forward is above spot. |
| Deep-ITM rows have `iv = 0` from CBOE | Normal. The parser preserves them; the exposure engine excludes them; IV is never imputed. |
| Front-expiry ATM IV far below VIX | 2-DTE ATM IV and 30-day VIX are different quantities. Check the term-structure output before assuming a bug. |
| Most of a 30k-row SPX chain is dropped | Expected with the default ±25% strike window and 60-day DTE cap. Read the row accounting; widen the filters if you want the whole curve. |
| `pyarrow not installed` in the logs | Harmless. SQLite is authoritative; Parquet is an optional mirror. |
| A calendar has `max profit` far above the debit | Correct at front expiry: the short leg expires while the back leg retains extrinsic value. The number assumes back-month IV is unchanged, which the candidate's notes state. |
| A candidate reports `max loss UNBOUNDED` | Deliberate. The payoff is still descending at the window edge; clipping it would understate real risk. |
| `strategy` proposes nothing | No archetype's flow conditions were met, or no liquid strikes cleared the gates. A forced suggestion would be worse. |
| The call credit spread ranks below the put credit spread on identical conditions | The counter-flow discount: a bearish structure in a positive-bias regime is discounted, and says so in its notes. |
| Structure `charm_shares_per_day` rounds to 0.0 | Honest for a single spread — charm exposure at one-contract scale genuinely is near zero. |
| Web app shows stale data | By design: it reads the store. The watch loop or an explicit Refresh updates it. |
| First `serve` run downloads files | One-time asset vendoring so the CSP can forbid remote scripts. |
| `TestClient` fails with "no current event loop" | Python 3.9 + `asyncio.run` clearing the thread's loop. Use `run_async` in tests/test_web.py. |
| The diagram looks out of date | It is generated. Run `make diagram`; do not hand-edit `docs/`. |
| `requirements.txt` differs from `pyproject.toml` | Intentional: pyproject declares ranges, requirements pins the tested versions. |
| `watch` appears to do nothing | Outside market hours with `market_hours_only: true`. Use `--force`. |
| NYSE open on Fri 2021-12-31 despite Jan 1 falling on a Saturday | Correct. The exchange does not apply the federal weekend-observance rule across a year boundary. Test pins it. |
| April 2025 SPX expiry is Thursday the 17th | Correct. The third Friday (Apr 18) was Good Friday, so expiration rolls back a business day. |

---

## 11. Domain background

Enough to make correct decisions in this codebase; `README.md` §*The concepts, briefly* has the fuller version.

Options dealers are delta-neutral by mandate. Anything that changes an option's delta forces a trade in the underlying:

- **Gamma** — delta changes because spot moved. Long-gamma dealers hedge counter-trend (damping vol); short-gamma dealers hedge pro-trend (amplifying it). The sign flip happens at the **zero-gamma level**.
- **Vanna** — delta changes because IV moved. Dealers short downside puts buy back hedges as IV falls: mechanical buying with no move in spot. Reverses on a vol spike.
- **Charm** — delta changes because time passed. Same mechanism, triggered by the calendar. **Accelerates into expiry**, which is why flow concentrates in expiration week, and why a weekend delivers three days of decay to re-hedge on Monday.

These flows are generated by open interest, so they **stop when that open interest settles**. The post-OpEx window is a flow vacuum: the market loses a mechanical bid abruptly. VIX expiration sits 30 days before the *following* month's SPX expiration (because VIX measures 30-day forward vol) and its SOQ settlement forces real SPX activity that morning.

The framework is a **probability-shading tool, not a signal generator**. `regime.py` deliberately outputs `conflicted` rather than forcing a directional call when signals disagree, because that is genuinely the most common state. Preserve that honesty in any change you make to the classifier.
