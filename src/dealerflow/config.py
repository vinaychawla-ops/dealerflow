"""Configuration: layered, validated, and fully documented.

Precedence (highest wins)
-------------------------
1. Explicit CLI flags
2. Environment variables / ``.env`` (prefix ``DEALERFLOW_``, nested with ``__``)
3. ``config.yaml`` (path via ``--config`` or ``DEALERFLOW_CONFIG``)
4. The defaults in this file

Secrets (API keys) belong in ``.env`` or the environment, never in ``config.yaml`` — the
YAML file is meant to be committed to your own repo, the ``.env`` file is gitignored.

Every field carries a description that is reproduced in the README's configuration table,
so there is exactly one place where the meaning of a setting is defined.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .errors import ConfigError

try:  # pydantic-settings >= 2.3
    from pydantic_settings import NoDecode
    from typing_extensions import Annotated

    #: List fields that must accept a plain comma-separated environment variable.
    #:
    #: By default pydantic-settings JSON-decodes any complex-typed field coming from the
    #: environment, so ``DEALERFLOW_WATCHLIST=SPX,SPY`` fails with a parse error before our
    #: validator ever runs — the user would have to write ``'["SPX","SPY"]'``. ``NoDecode``
    #: suppresses that pre-parsing and lets the ``_split_csv`` validator below handle both
    #: forms.
    _CsvList = Annotated[List[str], NoDecode]
except ImportError:  # pragma: no cover - older pydantic-settings
    _CsvList = List[str]  # type: ignore[misc]

__all__ = ["MarketConfig", "OutputConfig", "Settings", "WatchConfig", "load_settings"]


class MarketConfig(BaseModel):
    """Pricing assumptions and chain-filtering defaults."""

    risk_free_rate: float = Field(
        0.04,
        description="Continuous risk-free rate as a decimal (0.04 == 4%). Affects the "
        "forward and therefore the exact location of vanna's sign change.",
    )
    dividend_yield: float = Field(
        0.013,
        description="Continuous dividend yield of the underlying. ~0.013 for SPX/SPY. "
        "Setting this to 0 biases call deltas upward.",
    )
    contract_multiplier: float = Field(
        100.0, description="Shares per contract. 100 for listed US equity and index options."
    )
    max_dte: Optional[int] = Field(
        60,
        description="Ignore expiries beyond this many calendar days. Keeps LEAPS delta from "
        "swamping front-cycle flow. null to disable.",
    )
    strike_window: Optional[float] = Field(
        0.25,
        description="Keep strikes within this fraction of spot (0.25 == ±25%). null to disable.",
    )
    min_open_interest: float = Field(
        0.0, description="Drop contracts at or below this open interest before aggregating."
    )
    dealer_convention: str = Field(
        "standard",
        description="'standard' (dealers long calls / short puts) or 'inverted' "
        "(stress test). The single largest modelling assumption.",
    )

    @field_validator("dealer_convention")
    @classmethod
    def _check_convention(cls, v: str) -> str:
        if v not in {"standard", "inverted"}:
            raise ValueError("dealer_convention must be 'standard' or 'inverted'")
        return v

    @field_validator("risk_free_rate", "dividend_yield")
    @classmethod
    def _sane_rate(cls, v: float) -> float:
        if not -0.05 <= v <= 0.25:
            raise ValueError(f"rate {v} is outside the sane range [-0.05, 0.25] — is it a percent?")
        return v


class WatchConfig(BaseModel):
    """Scheduling behaviour for the ``watch`` command."""

    interval_minutes: int = Field(
        60,
        description="Minutes between snapshots during market hours. 60 is plenty for "
        "cycle/regime work; 5-15 only makes sense with a real-time provider.",
    )
    market_hours_only: bool = Field(
        True,
        description="Skip ticks outside the 09:30-16:00 ET session. Delayed feeds do not "
        "update overnight, so off-hours ticks just re-store identical data.",
    )
    snapshot_at_open: bool = Field(
        True,
        description="Take an extra snapshot shortly after the open, where charm-driven "
        "rebalancing concentrates.",
    )
    snapshot_at_close: bool = Field(
        True,
        description="Take an extra snapshot near the close, the other end of the intraday "
        "hedging pattern and the cleanest daily record.",
    )
    open_offset_minutes: int = Field(
        10, description="Minutes after 09:30 ET for the opening snapshot."
    )
    close_offset_minutes: int = Field(
        10, description="Minutes before 16:00 ET for the closing snapshot."
    )
    run_immediately: bool = Field(
        True, description="Take one snapshot on startup instead of waiting for the first tick."
    )

    @field_validator("interval_minutes")
    @classmethod
    def _min_interval(cls, v: int) -> int:
        if v < 1:
            raise ValueError("interval_minutes must be at least 1")
        return v


class OutputConfig(BaseModel):
    """Where artifacts land."""

    directory: Path = Field(
        Path("output"), description="Charts, reports and exports are written here."
    )
    chart_dpi: int = Field(140, description="Raster DPI for saved charts.")
    chart_style: str = Field(
        "dark", description="'dark' or 'light'. Affects generated chart palettes only."
    )
    write_charts: bool = Field(True, description="Render charts on analyze/report runs.")

    @field_validator("chart_style")
    @classmethod
    def _check_style(cls, v: str) -> str:
        if v not in {"dark", "light"}:
            raise ValueError("chart_style must be 'dark' or 'light'")
        return v


class WebConfig(BaseModel):
    """Settings for the web application (``dealerflow serve``).

    Secrets belong in the environment, never in ``config.yaml``:
    ``DEALERFLOW_WEB__PASSWORD_HASH`` and ``DEALERFLOW_WEB__SECRET_KEY``.
    """

    password_hash: Optional[str] = Field(
        None,
        description="scrypt hash from `dealerflow hash-password`. When unset the app runs in "
        "OPEN MODE and refuses to bind to anything but loopback.",
    )
    secret_key: Optional[str] = Field(
        None,
        description="Key used to sign session cookies. Unset means a random key per start, "
        "which invalidates sessions on restart. Required for a real deployment.",
    )
    secure_cookies: bool = Field(
        False,
        description="Mark the session cookie Secure (HTTPS only). Set true behind TLS; leave "
        "false for plain-HTTP local use or the cookie will never be sent.",
    )
    session_max_age_seconds: int = Field(
        604800, description="Session lifetime in seconds. Default one week."
    )
    refresh_max_per_window: int = Field(
        3,
        description="Manual provider refreshes allowed per window, per symbol. This protects "
        "the upstream feed from being hammered by your server, not the server itself.",
    )
    refresh_window_seconds: float = Field(
        300.0, description="Window for the refresh rate limit, in seconds."
    )
    enable_api_docs: bool = Field(
        False,
        description="Expose /api/docs. Off by default: it is an unnecessary surface on a "
        "public host.",
    )
    default_symbol: Optional[str] = Field(
        None,
        description="Symbol the overview links to first. Defaults to the first watchlist entry.",
    )

    @field_validator("session_max_age_seconds")
    @classmethod
    def _positive_session(cls, v: int) -> int:
        if v < 60:
            raise ValueError("session_max_age_seconds must be at least 60")
        return v


class Settings(BaseSettings):
    """Top-level configuration object.

    Environment variables use the ``DEALERFLOW_`` prefix and ``__`` for nesting, e.g.
    ``DEALERFLOW_MARKET__RISK_FREE_RATE=0.045`` or ``DEALERFLOW_WATCH__INTERVAL_MINUTES=30``.
    """

    model_config = SettingsConfigDict(
        env_prefix="DEALERFLOW_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---------------------------------------------------------------- universe
    watchlist: _CsvList = Field(
        default_factory=lambda: ["SPX", "SPY", "QQQ"],
        description="Underlyings monitored by default. SPX is the cleanest read (index "
        "options are where the structural hedging book lives); SPY/QQQ add ETF flow.",
    )
    providers: _CsvList = Field(
        default_factory=lambda: ["cboe", "yfinance"],
        description="Providers tried in order. The first success wins; chains are never "
        "merged across providers.",
    )

    # ---------------------------------------------------------------- secrets
    tradier_token: Optional[str] = Field(
        None, description="Tradier API token. Set via environment/.env, not config.yaml."
    )
    tradier_sandbox: bool = Field(False, description="Use Tradier's sandbox host.")
    polygon_key: Optional[str] = Field(None, description="Polygon.io API key.")
    fixture_path: Optional[Path] = Field(
        None,
        description="Path to a chain fixture file or directory, used by the 'fixture' "
        "provider. Lets you run the whole tool offline against a saved chain — useful for "
        "development, for reproducing someone else's exact numbers, and for the test suite.",
    )

    # ---------------------------------------------------------------- storage
    store_path: Path = Field(
        Path("data/dealerflow.db"),
        description="SQLite database holding every snapshot and computed metric.",
    )
    parquet_dir: Optional[Path] = Field(
        Path("data/parquet"),
        description="Optional Parquet mirror of raw chains (requires the 'parquet' extra). "
        "null to disable.",
    )
    retain_snapshot_days: int = Field(
        400,
        description="Snapshots older than this are removed by 'dealerflow prune'. 400 keeps "
        "a full year plus a comparison buffer.",
    )

    # ---------------------------------------------------------------- sections
    # The type: ignore is needed because mypy runs without the pydantic plugin here, so it
    # cannot see that every field on these models has a default and the class is therefore
    # a valid zero-argument factory.
    market: MarketConfig = Field(default_factory=MarketConfig)  # type: ignore[arg-type]
    web: WebConfig = Field(default_factory=WebConfig)  # type: ignore[arg-type]
    watch: WatchConfig = Field(default_factory=WatchConfig)  # type: ignore[arg-type]
    output: OutputConfig = Field(default_factory=OutputConfig)  # type: ignore[arg-type]

    # ---------------------------------------------------------------- alerting
    alerts_file: Optional[Path] = Field(
        Path("alerts.yaml"),
        description="Declarative alert rules. Missing file means alerting is disabled.",
    )
    notifiers: _CsvList = Field(
        default_factory=lambda: ["console"],
        description="Active notifiers: console, file, discord, slack, email.",
    )
    discord_webhook_url: Optional[str] = Field(None, description="Discord webhook URL.")
    slack_webhook_url: Optional[str] = Field(None, description="Slack incoming-webhook URL.")
    alert_log_file: Path = Field(
        Path("output/alerts.jsonl"), description="Path for the 'file' notifier (JSON lines)."
    )
    smtp_host: Optional[str] = Field(None, description="SMTP host for the email notifier.")
    smtp_port: int = Field(587, description="SMTP port (587 for STARTTLS).")
    smtp_user: Optional[str] = Field(None, description="SMTP username.")
    smtp_password: Optional[str] = Field(None, description="SMTP password or app password.")
    email_from: Optional[str] = Field(None, description="From address for alert emails.")
    email_to: _CsvList = Field(default_factory=list, description="Recipient addresses.")

    # ---------------------------------------------------------------- logging
    log_level: str = Field("INFO", description="DEBUG, INFO, WARNING, or ERROR.")
    log_format: str = Field("console", description="'console' or 'json'.")
    log_file: Optional[Path] = Field(
        None, description="Optional JSON-lines log file, in addition to stderr."
    )

    @field_validator("watchlist", "providers", "notifiers", "email_to", mode="before")
    @classmethod
    def _split_csv(cls, v: Any) -> Any:
        """Accept comma-separated strings from environment variables."""
        if isinstance(v, str):
            return [item.strip() for item in v.split(",") if item.strip()]
        return v

    @field_validator("watchlist")
    @classmethod
    def _upper(cls, v: List[str]) -> List[str]:
        return [s.strip().upper() for s in v if s.strip()]

    @model_validator(mode="after")
    def _validate_providers(self) -> Settings:
        from .providers import available_providers

        known = set(available_providers())
        unknown = [p for p in self.providers if p not in known]
        if unknown:
            raise ValueError(
                f"unknown provider(s) {unknown}. Available: {', '.join(sorted(known))}"
            )
        if not self.providers:
            raise ValueError("at least one provider must be configured")
        return self

    # ---------------------------------------------------------------- helpers
    def provider_kwargs(self) -> Dict[str, Dict[str, Any]]:
        """Per-provider constructor arguments, assembled from secrets."""
        return {
            "tradier": {"token": self.tradier_token, "sandbox": self.tradier_sandbox},
            "polygon": {"api_key": self.polygon_key},
            "cboe": {},
            "yfinance": {},
            "fixture": {"path": self.fixture_path},
        }

    def dealer_convention_obj(self) -> Any:
        from .models import INVERTED_CONVENTION, STANDARD_CONVENTION

        return (
            STANDARD_CONVENTION
            if self.market.dealer_convention == "standard"
            else INVERTED_CONVENTION
        )

    def exposure_config(self) -> Any:
        from .exposure import ExposureConfig

        return ExposureConfig(
            rate=self.market.risk_free_rate,
            div_yield=self.market.dividend_yield,
            contract_multiplier=self.market.contract_multiplier,
            min_open_interest=self.market.min_open_interest,
            max_dte=self.market.max_dte,
            strike_window=self.market.strike_window,
        )

    def ensure_directories(self) -> None:
        """Create the output, data and parquet directories if they do not exist."""
        self.output.directory.mkdir(parents=True, exist_ok=True)
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        if self.parquet_dir is not None:
            self.parquet_dir.mkdir(parents=True, exist_ok=True)


def load_settings(config_path: Optional[Path] = None, **overrides: Any) -> Settings:
    """Load settings from YAML + environment, applying ``overrides`` last.

    Parameters
    ----------
    config_path:
        Explicit YAML path. Falls back to ``DEALERFLOW_CONFIG``, then ``./config.yaml``.
    overrides:
        Values from CLI flags. ``None`` values are ignored so an unset flag never clobbers
        a configured value.

    Raises
    ------
    ConfigError
        On unreadable YAML or a validation failure, with the offending field named.
    """
    path = config_path or os.environ.get("DEALERFLOW_CONFIG") or "config.yaml"
    data: Dict[str, Any] = {}
    p = Path(path).expanduser()
    if p.exists():
        try:
            loaded = yaml.safe_load(p.read_text()) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"could not parse {p}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ConfigError(f"{p} must contain a YAML mapping at the top level")
        data = loaded

    data = _drop_env_overridden(data)

    clean = {k: v for k, v in overrides.items() if v is not None}
    merged = {**data, **clean}

    try:
        return Settings(**merged)
    except Exception as exc:  # pydantic ValidationError has a good message
        raise ConfigError(f"invalid configuration: {exc}") from exc


def _drop_env_overridden(
    data: Dict[str, Any],
    *,
    prefix: str = "DEALERFLOW_",
    delimiter: str = "__",
) -> Dict[str, Any]:
    """Remove YAML keys that an environment variable is meant to override.

    Why this is necessary
    ---------------------
    Values handed to ``Settings(**kwargs)`` are *init* arguments, and pydantic-settings ranks
    init arguments **above** environment variables. Passing the whole YAML file as kwargs
    therefore inverts the documented precedence: ``config.yaml`` would silently beat
    ``DEALERFLOW_*``, so a user exporting ``DEALERFLOW_WATCHLIST=SPX`` would see no effect
    whenever a ``watchlist:`` key existed in their YAML.

    Rather than reorder pydantic's sources (which would require the YAML path to be known at
    class-definition time, and it is a runtime flag), we drop exactly the YAML keys that the
    environment is already speaking for. Everything else in the YAML still applies.

    Nesting is handled one level down, which is as deep as this schema goes:
    ``DEALERFLOW_MARKET__RISK_FREE_RATE`` removes only ``market.risk_free_rate``, leaving the
    rest of the ``market:`` block intact.
    """
    if not data:
        return data

    out: Dict[str, Any] = {}
    for key, value in data.items():
        env_key = f"{prefix}{key.upper()}"
        if env_key in os.environ:
            continue  # the environment owns this key entirely

        if isinstance(value, dict):
            nested = {
                sub_key: sub_value
                for sub_key, sub_value in value.items()
                if f"{env_key}{delimiter}{str(sub_key).upper()}" not in os.environ
            }
            if nested:
                out[key] = nested
            continue

        out[key] = value
    return out
