import json
import logging
import os
from dataclasses import dataclass, fields

from dotenv import load_dotenv


DEFAULT_MIN_EV = 0.20
DEFAULT_MAX_BET_SIZE_USD = 3.0
DEFAULT_DAILY_LIMIT_USD = 15.0

# Entry-side pricing (see BaseBrain.evaluate() in brains/base.py). Distinct
# from wang_base_lambda below, which is the oracle3-calibrated hierarchical
# prior used only by the exit-side Wang-edge-decay check in
# trading/risk_manager.py - changing that one would silently alter open-
# position exit behavior, so entry calibration gets its own constant.
#
# entry_k is the entry-side TRUST DIAL for brains/pricing_engine.
# market_anchored_shrink(): post = sigmoid(logit(market) + k*(logit(brain) -
# logit(market))), k in [0, 1]. k=0 defers fully to the market (brain
# ignored); k=1 trusts the brain fully; in between trusts that fraction of
# the brain's divergence from the market, in logit space. When brain ==
# market, post == market for every k (no manufactured edge).
#
# This is the third entry-side design. It replaced (1) the old WANG_LAMBDA
# probit shift (crossover bug) and (2) a shrink-toward-0.5 step + separate
# model_weight blend, which manufactured a spurious YES edge on cheap markets
# even on brain/market agreement. entry_k subsumed the old model_weight.
#
# Default (0.4) is a CONSERVATIVE, MARKET-LEANING starting value, not a fitted
# calibration. Two independent analyses (historical backtest: r=-0.103,
# p=0.189; and a trade-rate analysis) found the brain's divergence from the
# market carries no usable signal yet in the traded range - the market is at
# least as well calibrated as the brain - so the model should only lightly
# influence price (defer mostly to market) until forward dry-run data, via
# scripts/forward_calibration.py, shows divergence predicts outcomes. Raise
# entry_k toward 1.0 only when that evidence appears.
DEFAULT_ENTRY_K = 0.4                # trust dial [0,1]; 0 = market only, 1 = brain only


def _env_bool(name: str, default: str) -> bool:
    return str(os.getenv(name, default)).strip().lower() in ("true", "1", "t")


def _env_first(*names: str, default: str = "") -> str:
    for name in names:
        value = str(os.getenv(name, "")).strip()
        if value:
            return value
    return default


DEPLOYMENT_ENVIRONMENTS = ("production", "staging")


def deployment_environment() -> str:
    """Which deployment this process runs as: "staging" or "production".

    Read from DEPLOYMENT_ENV; unset means Production, so the existing
    Production container (whose env file predates this setting) needs no
    change. This is a property of the deployment, not of a wallet, so it is
    read from the process env even when the wallet config comes from a file.
    """
    value = str(os.getenv("DEPLOYMENT_ENV", "")).strip().lower() or "production"
    if value not in DEPLOYMENT_ENVIRONMENTS:
        allowed = " or ".join(f"'{name}'" for name in DEPLOYMENT_ENVIRONMENTS)
        raise ValueError(f"DEPLOYMENT_ENV must be {allowed}, got '{value}'")
    return value


@dataclass
class TradingConfig:
    min_ev: float = DEFAULT_MIN_EV
    min_tte_minutes: int = 60
    max_tte_days: int = 180

    # The one daily budget (see trading/account.py): every entry spends the
    # Stake (max_bet_size_usd), capped at what is left of daily_limit_usd,
    # and at most max_daily_trades entries happen per UTC day.
    daily_limit_usd: float = DEFAULT_DAILY_LIMIT_USD
    max_bet_size_usd: float = DEFAULT_MAX_BET_SIZE_USD

    min_trading_balance: float = 5.0
    trading_mode: str = "dry_run"
    paper_balance_usd: float = 1000.0

    take_profit_pct: float = 0.20
    stop_loss_pct: float = -0.50
    min_hold_ev: float = -0.10

    loop_delay_seconds: float = 2.0
    max_daily_trades: int = 10
    private_key: str = ""
    proxy_address: str = ""
    signature_type: int = 2

    # Third-party data source keys — hunters receive these via constructor
    # injection (see hunters/economy.py), never os.getenv().
    fred_api_key: str = ""

    # Wang Transform pricing (see brains/pricing_engine.py).
    wang_base_lambda: float = 0.183  # exit-side only - see trading/risk_manager.py
    wang_min_edge: float = 0.05  # minimum |wang_edge| (probability points) to consider a trade

    # Entry-side trust dial consumed by BaseBrain.evaluate() (see
    # DEFAULT_ENTRY_K above).
    entry_k: float = DEFAULT_ENTRY_K

    # Risk management (see trading/account.py, trading/risk_manager.py).
    max_drawdown_pct: float = 0.20  # equity drop from peak that pauses new entries (position exits still allowed)

    def __post_init__(self):
        if self.trading_mode not in ("dry_run", "live_run"):
            raise ValueError(
                f"TRADING_MODE must be 'dry_run' or 'live_run', got '{self.trading_mode}'"
            )

        # entry_k is a trust weight that must live in [0, 1] (see
        # brains/pricing_engine.market_anchored_shrink). A value outside that
        # range is almost always a mistake - most dangerously a leftover
        # WANG_LAMBDA value (e.g. -0.75) mis-mapped onto entry_k, which the
        # blend would silently treat as k<=0, i.e. TOTAL deference to the
        # market (the brain ignored) rather than the intended behavior. Clamp loudly instead of failing
        # closed, so a bad env var never silently neuters the model.
        if not (0.0 <= self.entry_k <= 1.0):
            clamped = max(0.0, min(1.0, self.entry_k))
            logging.warning(
                "entry_k=%.4f is outside [0.0, 1.0]; clamping to %.4f. If this "
                "came from a leftover WANG_LAMBDA value, note the semantics "
                "changed: ENTRY_K is a trust weight in [0,1] (1.0 = trust "
                "the brain fully), not a probit lambda. See brains/pricing_engine.py.",
                self.entry_k, clamped,
            )
            self.entry_k = clamped

    @property
    def is_dry_run(self) -> bool:
        return self.trading_mode == "dry_run"

    @property
    def is_live_run(self) -> bool:
        return self.trading_mode == "live_run"

    @classmethod
    def from_env(cls) -> "TradingConfig":
        # Load local .env values when running outside Docker/AWS. This is a
        # side effect, so it only fires when a caller actually asks for the
        # process-env config — not on import of this module.
        load_dotenv("config/.env")

        # Deprecation guard: WANG_LAMBDA was the old entry-side env var. It is
        # no longer read (replaced by ENTRY_K, with different semantics - see
        # brains/pricing_engine.py). A deployment whose .env still sets it
        # would otherwise get no signal that the line is dead. Warn loudly so
        # the operator renames it; we deliberately do NOT translate the old
        # value, because a probit lambda and a [0,1] shrink strength are not
        # interchangeable.
        if os.getenv("WANG_LAMBDA") is not None and os.getenv("ENTRY_K") is None:
            logging.warning(
                "WANG_LAMBDA is set in the environment but is no longer used; "
                "it has been replaced by ENTRY_K (a trust dial in [0,1], 0 = "
                "market only, 1 = brain only, not a probit lambda). Falling "
                "back to ENTRY_K default (%.2f). Rename WANG_LAMBDA -> ENTRY_K "
                "in your .env to silence this.",
                DEFAULT_ENTRY_K,
            )

        return cls(
            min_ev=float(os.getenv("MIN_EV", str(DEFAULT_MIN_EV))),
            min_tte_minutes=int(os.getenv("MIN_TTE_MINUTES", "60")),
            max_tte_days=int(os.getenv("MAX_TTE_DAYS", "180")),
            daily_limit_usd=float(os.getenv("DAILY_LIMIT_USD", "15.0")),
            max_bet_size_usd=float(os.getenv("MAX_BET_SIZE_USD", "3.0")),
            min_trading_balance=float(os.getenv("MIN_TRADING_BALANCE", "5.0")),
            take_profit_pct=float(os.getenv("TAKE_PROFIT_PCT", "0.20")),
            stop_loss_pct=float(os.getenv("STOP_LOSS_PCT", "-0.50")),
            min_hold_ev=float(os.getenv("MIN_HOLD_EV", "-0.10")),
            loop_delay_seconds=float(os.getenv("ENGINE_LOOP_DELAY", "2.0")),
            max_daily_trades=int(os.getenv("MAX_DAILY_TRADES", "10")),
            trading_mode=os.getenv("TRADING_MODE", "dry_run").strip().lower(),
            paper_balance_usd=float(os.getenv("PAPER_BALANCE_USD", "1000.0")),
            private_key=_env_first("POLYMARKET_PRIVATE_KEY", "POLYGON_PRIVATE_KEY"),
            proxy_address=_env_first("POLYMARKET_PROXY_ADDRESS", "POLY_ADDRESS"),
            signature_type=int(os.getenv("SIGNATURE_TYPE", "2")),
            fred_api_key=_env_first("FRED_API_KEY"),
            wang_base_lambda=float(os.getenv("WANG_BASE_LAMBDA", "0.183")),
            wang_min_edge=float(os.getenv("WANG_MIN_EDGE", "0.05")),
            entry_k=float(os.getenv("ENTRY_K", str(DEFAULT_ENTRY_K))),
            max_drawdown_pct=float(os.getenv("MAX_DRAWDOWN_PCT", "0.20")),
        )

    @classmethod
    def from_file(cls, path: str) -> "TradingConfig":
        """Load a wallet's trading parameters from its config.json."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        defaults = cls()
        field_types = {f.name: f.type for f in fields(cls)}

        def _cast(name: str, raw_value):
            target_type = field_types.get(name)
            try:
                if target_type is bool:
                    return bool(raw_value)
                if target_type is int:
                    return int(raw_value)
                if target_type is float:
                    return float(raw_value)
            except (TypeError, ValueError):
                return getattr(defaults, name)
            return raw_value

        kwargs = {
            name: _cast(name, data[name])
            for name in field_types
            if name in data and data[name] is not None
        }
        return cls(**kwargs)
