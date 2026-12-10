"""Polymarket's taker fee: the market's fee schedule and the one formula.

    fee = shares x rate x (p x (1 - p)) ** exponent, in USD, takers only,
    rounded to 5 decimals (https://docs.polymarket.com/trading/fees).

The schedule travels with the market (MarketData / MarketRef), read from the
Gamma market object. The docs give the formula for exponent 1, the only one
sampled; how another exponent enters is unconfirmed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Mapping, Optional

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FeeSchedule:
    rate: float            # 0.0 for a fee-free market
    exponent: float = 1.0

    def per_share(self, price: float) -> float:
        return self.rate * (float(price) * (1.0 - float(price))) ** self.exponent

    def cost_per_share(self, price: float) -> float:
        """What buying one share at *price* costs: the price plus its fee."""
        return float(price) + self.per_share(price)

    def fee(self, price: float, shares: float) -> float:
        """Fee in USD on *shares* filled at *price*."""
        return round(float(shares) * self.per_share(price), 5)


# For a market whose schedule is unknown: the mean of the 14 category rates
# on the fees page (0.0293, rounded).
ASSUMED_FEE_SCHEDULE = FeeSchedule(rate=0.03)


def fee_schedule_or_assumed(schedule: Optional[FeeSchedule], market: str) -> FeeSchedule:
    """*schedule*, or the assumed one (logged) when *market*'s is unknown."""
    if schedule is not None:
        return schedule
    logger.warning(f"[FEES] No fee schedule for {market}; assuming rate {ASSUMED_FEE_SCHEDULE.rate}")
    return ASSUMED_FEE_SCHEDULE


def fee_schedule_from_gamma(market: Mapping[str, Any]) -> Optional[FeeSchedule]:
    """The schedule on a Gamma market object (feesEnabled, feeSchedule), or
    None when it doesn't say."""
    if market.get("feesEnabled") is False:
        return FeeSchedule(rate=0.0)
    raw = market.get("feeSchedule")
    if not isinstance(raw, Mapping):
        return None
    try:
        exponent = raw.get("exponent")
        return FeeSchedule(
            rate=float(raw["rate"]), exponent=1.0 if exponent is None else float(exponent),
        )
    except (KeyError, TypeError, ValueError):
        return None
