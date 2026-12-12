"""Discovery filters of BasePolymarketHunter, through CryptoHunter.hunt()
on a FakeGamma transport and a FakeSpotVol client."""
import json

import pytest

from core.fees import FeeSchedule
from hunters.crypto import CryptoHunter
from tests.tick_harness import FakeGamma, FakeSpotVol


def _event(title="Bitcoin Price Market", price=0.55, volume=500_000, question="Will BTC exceed $95000?",
           market_id="tok1", no_id="tok2", closed=False):
    return {
        "title": title,
        "slug": "bitcoin-price-market",
        "markets": [
            {
                "closed": closed,
                "clobTokenIds": json.dumps([market_id, no_id]),
                "lastTradePrice": price,
                "bestBid": price,
                "bestAsk": price,
                "volume": volume,
                "question": question,
                "groupItemTitle": "Yes",
            }
        ],
    }


def _hunt(*events, http_get=None):
    hunter = CryptoHunter(
        http_get=http_get or FakeGamma(events),
        data_client=FakeSpotVol({"BTCUSDT": 95_000.0, "ETHUSDT": 3_000.0, "SOLUSDT": 150.0}),
    )
    return hunter.hunt()


def test_scan_returns_market_on_valid_event():
    [result] = _hunt(_event())
    assert result.market_id == "tok1"
    assert result.no_market_id == "tok2"
    assert result.strike_price == 95_000.0
    assert result.asset_type == "Crypto::BTCUSDT"


@pytest.mark.parametrize("price", [0.15, 0.90])  # both sides outside the bounds
def test_scan_rejects_price_outside_the_bounds(price):
    assert _hunt(_event(price=price)) == []


def test_scan_rejects_no_strike_extracted():
    # No numbers in question → extract_crypto_strike returns None
    assert _hunt(_event(question="Will Bitcoin hit a new all-time high?")) == []


def test_scan_rejects_volume_below_minimum():
    assert _hunt(_event(volume=1_000)) == []


def test_scan_skips_closed_markets():
    assert _hunt(_event(closed=True)) == []


def test_scan_returns_every_qualifying_market():
    low = _event(volume=100_000, market_id="tokLow")
    high = _event(volume=300_000, market_id="tokHigh")
    assert [m.market_id for m in _hunt(low, high)] == ["tokLow", "tokHigh"]


def test_scan_stops_on_a_gamma_error():
    calls = []

    def failing(url, params):
        calls.append(params)
        raise RuntimeError("HTTP 500")

    assert _hunt(http_get=failing) == []
    assert len(calls) == 1


@pytest.mark.parametrize("gamma_fields, schedule", [
    ({"feesEnabled": True, "feeSchedule": {"rate": 0.01, "exponent": 1, "takerOnly": True}}, FeeSchedule(0.01)),
    ({"feesEnabled": False, "feeSchedule": {"rate": 0.05, "exponent": 1}}, FeeSchedule(0.0)),
    ({}, None),  # unknown
])
def test_scan_carries_the_markets_fee_schedule(gamma_fields, schedule):
    event = _event()
    event["markets"][0].update(gamma_fields)

    [result] = _hunt(event)

    assert result.fee_schedule == schedule
