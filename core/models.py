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
    best_bid: Optional[float] = None     # YES book's best bid (Gamma bestBid)
    best_ask: Optional[float] = None     # YES book's best ask (Gamma bestAsk)

    def executable_price(self, side: str) -> float:
        """What one share of *side* costs right now: the best ask for YES,
        one minus the best bid for NO. Hunters only pass on markets that
        have both quotes."""
        if self.best_bid is None or self.best_ask is None:
            raise ValueError(f"{self.market_id}: no executable price without best bid and ask")
        if str(side).upper() == "NO":
            return 1.0 - float(self.best_bid)
        return float(self.best_ask)

    def implied_prob(self) -> float:
        """The market's YES probability: the midpoint of its best bid and ask."""
        self.executable_price("YES")  # both quotes are there
        return (float(self.best_bid) + float(self.best_ask)) / 2.0


@dataclass
class TradeSignal:
    post_prob: float        # final P(YES): the brain's raw probability anchored to the market (entry_k)
    expected_value: float   # EV of the chosen side, computed off post_prob
    is_tradable: bool       # meets the EV threshold
    entry_cost: float       # entry_price plus the taker fee per share

    # Pricing diagnostics (see BaseBrain.evaluate() in brains/base.py) -
    # populated even when is_tradable is False, so callers can log why.
    pre_prob: float = 0.0            # the brain's unadjusted model output
    entry_k: float = 0.0             # the market-anchor trust dial applied, [0, 1]
    edge: float = 0.0                # the chosen side's fair value minus its Executable price
    side: str = "YES"                # YES or NO - whichever side has the larger EV
    ev_yes: float = 0.0
    ev_no: float = 0.0
    entry_price: float = 0.0         # Executable price of the chosen side (YES ask, 1 - YES bid)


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
