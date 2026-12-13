"""
CryptoHunter: Hunts Polymarket for cryptocurrency price prediction markets.
"""

from typing import List, Optional

from core.models import MarketData
from .parsers import extract_crypto_strike
from .clients.ccxt_client import CCXTDataClient

from .base import BasePolymarketHunter, match_whole_word


class CryptoHunter(BasePolymarketHunter):
    """Hunt markets related to cryptocurrency prices (BTC, ETH, SOL).

    Discovery reads Gamma events tagged `crypto`. Each event's asset is the
    one symbol whose words appear in its title/slug as whole words.

    Live truth: the data client's enriched package (spot price, realized
    vol, funding rate, volume, spread), fetched once per asset per hunt and
    reused for every market on that asset; its spot price is the anchor
    strikes are validated against.
    """

    TAG_SLUG = "crypto"
    DEFAULT_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

    _ASSET_WORDS = {
        "BTCUSDT": ("bitcoin", "btc"),
        "ETHUSDT": ("ethereum", "eth"),
        "SOLUSDT": ("solana", "sol"),
    }

    def __init__(self, symbols: Optional[list] = None, data_client=None, **kwargs):
        super().__init__(**kwargs)
        self.symbols = symbols or list(self.DEFAULT_SYMBOLS)
        self.data_client = data_client or CCXTDataClient()
        self._truth: dict = {}  # symbol -> enriched data package, this hunt

    def get_topic_type(self) -> str:
        return "Crypto"

    def get_anchor_value(self) -> Optional[float]:
        for symbol in self.symbols:
            price = self.data_client.get_latest_value(symbol)
            if price and price > 0:
                return price
        return None

    def extract_strike(self, text: str, anchor: float) -> Optional[float]:
        return extract_crypto_strike(text, anchor)

    def match_asset(self, event) -> Optional[str]:
        words = {s: w for s, w in self._ASSET_WORDS.items() if s in self.symbols}
        return match_whole_word(f"{event.get('title', '')} {event.get('slug', '')}", words)

    def anchor_for(self, asset: str) -> Optional[float]:
        truth = self._enriched(asset)
        return float(truth.get("spot_price") or 0.0) if truth else None

    def hunt(self, log_func=None) -> List[MarketData]:
        self._truth = {}  # spot and volatility are fetched afresh each hunt
        return super().hunt(log_func)

    def _enriched(self, symbol: str) -> Optional[dict]:
        if symbol not in self._truth:
            try:
                self._truth[symbol] = self.data_client.get_enriched_data(symbol)
            except Exception as e:
                print(f"[CryptoHunter] data error for {symbol}: {e}")
                self._truth[symbol] = None
        return self._truth[symbol]

    def get_live_truth(self, market: MarketData) -> Optional[dict]:
        """Return the full enriched data package (spot price, realized vol,
        funding rate, volume, spread) — not just a spot price. HybridCryptoBrain
        uses the richer package; anything expecting a plain float should read
        the "spot_price" key.
        """
        if not market or not market.asset_type.startswith("Crypto::"):
            return None
        return self._enriched(market.asset_type.split("::", 1)[1])
