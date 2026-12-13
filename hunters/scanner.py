"""
Polymarket module: market scanner/coordinator.

- PolymarketScannerHunter : coordinator that runs discovery and pricing passes across hunters.

PolymarketClient (the HTTP wrapper for Gamma API event search and CLOB
balance fetching) moved to core/polymarket_client.py — it doesn't need
CryptoHunter/scipy-pricing, so callers that only want it (e.g. the dashboard)
shouldn't have to import this whole hunting/pricing module to get it. Import
it from core.polymarket_client instead.
"""

from typing import List, Optional, Tuple

from brains.base import calculate_tte
from core.models import MarketData
from hunters.crypto import CryptoHunter


# ---------------------------------------------------------------------------
# PolymarketScannerHunter
# ---------------------------------------------------------------------------

class PolymarketScannerHunter:
    """Coordinator hunter that runs one complete discovery pass per tick."""

    def __init__(self, bridge, executor, config, hunters: Optional[list] = None):
        self.bridge = bridge
        self.executor = executor
        self.config = config
        self.hunters = hunters or [CryptoHunter()]
        self.min_ev = float(config.min_ev)

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    def get_active_markets(self, log_func) -> List[Tuple[MarketData, object]]:
        """Every market the hunters find this tick, with the hunter that
        found it, minus those outside the TTE bounds."""
        min_tte_days = float(self.config.min_tte_minutes) / (24.0 * 60.0)
        found: List[Tuple[MarketData, object]] = []

        for hunter in self.hunters:
            for market in hunter.hunt(log_func):
                expiry_hint = (
                    getattr(market, "expiry_date", None)
                    or getattr(market, "question", None)
                    or getattr(market, "market_name", None)
                )
                tte_days = calculate_tte(expiry_hint)

                if tte_days < min_tte_days or tte_days > float(self.config.max_tte_days):
                    log_func(
                        "FILTERED",
                        market.asset_type,
                        market.market_id,
                        {
                            "market_name": market.market_name,
                            "reason": "TTE out of bounds",
                            "tte_days": round(tte_days, 4),
                            "min_tte_minutes": self.config.min_tte_minutes,
                            "max_tte_days": self.config.max_tte_days,
                        },
                    )
                    continue

                found.append((market, hunter))

        return found
