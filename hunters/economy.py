"""
EconomyHunter: Hunts Polymarket for economic indicator prediction markets.
"""

from typing import Optional

from core.models import MarketData
from .parsers import extract_economy_strike
from .clients.fred import FredClient

from .base import BasePolymarketHunter, match_whole_word


class EconomyHunter(BasePolymarketHunter):
    """Hunt markets related to economic indicators (Fed Rate, CPI, etc.).

    Discovery reads Gamma events tagged `economy`. Anchor: FRED API
    (St. Louis Federal Reserve) via FredClient.
    """

    TAG_SLUG = "economy"

    # Indicator -> whole words that name it in an event title/slug.
    _INDICATOR_WORDS = {
        "CPI": ("inflation", "cpi", "consumer price"),
        "FedRate": ("fed funds", "fed rate", "federal funds"),
    }

    DEFAULT_INDICATORS = ["FedRate"]

    def __init__(self, indicators: Optional[list] = None, fred_api_key: Optional[str] = None, **kwargs):
        super().__init__(**kwargs)
        self.indicators = indicators or list(self.DEFAULT_INDICATORS)
        self.fred_client = FredClient(api_key=fred_api_key)

    def get_topic_type(self) -> str:
        return "Economy"

    def get_anchor_value(self) -> Optional[float]:
        if self.indicators:
            return self.fred_client.get_latest_value(self.indicators[0])
        return None

    def extract_strike(self, text: str, anchor_val: float) -> Optional[float]:
        return extract_economy_strike(text, anchor_val)

    def match_asset(self, event) -> Optional[str]:
        words = {i: w for i, w in self._INDICATOR_WORDS.items() if i in self.indicators}
        return match_whole_word(f"{event.get('title', '')} {event.get('slug', '')}", words)

    def anchor_for(self, asset: str) -> Optional[float]:
        return self.fred_client.get_latest_value(asset)

    def get_live_truth(self, market: MarketData) -> Optional[float]:
        if not market or not market.asset_type.startswith("Economy::"):
            return None
        try:
            indicator = market.asset_type.split("::", 1)[1]
            return self.fred_client.get_latest_value(indicator)
        except Exception as e:
            print(f"[EconomyHunter] get_live_truth error: {e}")
            return None
