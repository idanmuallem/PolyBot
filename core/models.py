from dataclasses import dataclass
from typing import Optional

from core.fees import FeeSchedule

# Market entry price bounds — shared by hunters, executor, and pipeline.
PRICE_FLOOR = 0.30
PRICE_CEILING = 0.80

@dataclass
class MarketData:
    market_id: str
    asset_type: str
    strike_price: float
    question: str
    market_name: str
    initial_price: float
    volume: float
    expiry_date: Optional[str] = None
    no_market_id: Optional[str] = None
    condition_id: Optional[str] = None   # Polymarket conditionId (0x...)
    slug: Optional[str] = None           # Polymarket market slug
    description: str = ""                # Gamma API's resolution-criteria text (see
                                          # brains/crypto.py's touch-vs-expiry classifier)
    fee_schedule: Optional[FeeSchedule] = None  # None: unknown (see core/fees.py)


@dataclass
class TradeSignal:
    post_prob: float        # final P(YES): the brain's raw probability anchored to the market (entry_k)
    expected_value: float   # EV of the chosen side, computed off post_prob
    kelly_size: float       # raw Kelly fraction (edge/odds) for the chosen side, unclamped
    is_tradable: bool       # meets EV threshold and positive kelly
    entry_cost: float       # entry_price plus the taker fee per share

    # Pricing diagnostics (see BaseBrain.evaluate() in brains/base.py) -
    # populated even when is_tradable is False, so callers can log why.
    pre_prob: float = 0.0            # the brain's unadjusted model output
    entry_k: float = 0.0             # the market-anchor trust dial applied, [0, 1]
    edge: float = 0.0                # post_prob - market_price (the YES price)
    confidence: float = 1.0          # [0, 1] scale applied to Kelly sizing downstream
    side: str = "YES"                # YES or NO - whichever side has the larger EV
    ev_yes: float = 0.0
    ev_no: float = 0.0
    entry_price: float = 0.0         # price of the chosen side (price_yes or 1 - price_yes)


@dataclass
class Position:
    market_id: str
    token_id: str
    initial_price: float
    current_price: float
    shares: float
    value: float
    pnl_ratio: float          # fraction: 0.25 = +25%, -0.50 = -50%
    side: str = "UNKNOWN"
    live_ev: float = 0.0
