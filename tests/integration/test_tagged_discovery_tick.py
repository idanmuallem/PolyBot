"""Integration: one engine tick discovers crypto markets with a tagged Gamma
fetch, evaluates every candidate and enters best-EV-first until the day's
budget stops it. Driven through tests/tick_harness.py with the real
CryptoHunter on a FakeGamma transport and a FakeSpotVol client, FakeVenues
and a real Ledger."""
from unittest.mock import patch

import pytest

from core.trading_config import TradingConfig
from hunters.crypto import CryptoHunter
from tests.tick_harness import FakeGamma, FakeSpotVol, gamma_event, make_tick_pipeline
from trading.fake_venue import FakeVenue
from trading.venue import MarketRef

SPOTS = {"BTCUSDT": 97_000.0, "ETHUSDT": 3_000.0, "SOLUSDT": 150.0}


def _config(**overrides):
    # entry_k=1.0: the patched brain probability is the fair value, so a
    # market's EV is fixed by its price alone (fair 0.70).
    values = dict(
        trading_mode="dry_run", min_ev=0.30, entry_k=1.0,
        daily_limit_usd=15.0, max_bet_size_usd=3.0, max_daily_trades=10,
        min_trading_balance=1.0, loop_delay_seconds=0.01,
    )
    values.update(overrides)
    return TradingConfig(**values)


def _pipeline(tmp_path, events, config=None, spot_vol=None):
    gamma = FakeGamma(events)
    spot_vol = spot_vol or FakeSpotVol(SPOTS)
    venue = FakeVenue(cash=1000.0)
    for event in events:
        market = event["markets"][0]
        token = market["clobTokenIds"].split('"')[1]
        venue.list_market(MarketRef(yes_token_id=token, no_token_id=f"{token}_no"), market["lastTradePrice"])
    hunter = CryptoHunter(http_get=gamma, data_client=spot_vol)
    pipeline, ctx, rows = make_tick_pipeline(
        tmp_path, paper=venue, config=config or _config(), hunters=[hunter],
    )
    return pipeline, ctx, rows, venue, gamma


async def _tick(pipeline, fair=0.70):
    with patch("brains.crypto.HybridCryptoBrain._calculate_probability", return_value=fair):
        await pipeline.tick()


def _bought(venue):
    return [token for op, token, _, _ in venue.fills if op == "buy"]


@pytest.mark.asyncio
async def test_one_tick_enters_candidates_best_ev_first_until_the_budget_stops_it(tmp_path):
    # Fair 0.70 everywhere: the cheapest market has the best EV. Gamma lists
    # them by volume, worst EV first, so the order entered is the EV order.
    events = [
        gamma_event("Bitcoin above $95,000?", "btc_50", 0.50, volume=900_000),
        gamma_event("Ethereum above $3,000?", "eth_40", 0.40, volume=800_000),
        gamma_event("Solana above $150?", "sol_35", 0.35, volume=700_000),
    ]
    pipeline, ctx, rows, venue, _ = _pipeline(tmp_path, events, _config(daily_limit_usd=6.0))

    await _tick(pipeline)

    assert _bought(venue) == ["sol_35", "eth_40"]
    assert {h.token_id for h in ctx.ledger.open_positions()} == {"sol_35", "eth_40"}
    assert pipeline.account.snapshot().spent_today == pytest.approx(6.0)


@pytest.mark.asyncio
async def test_a_title_with_an_asset_substring_is_not_evaluated(tmp_path):
    events = [
        gamma_event("Will Pete Hegseth be out by $3,000?", "hegseth", 0.40, slug="pete-hegseth-out"),
        gamma_event("Bitcoin above $95,000?", "btc", 0.40),
    ]
    pipeline, ctx, rows, venue, _ = _pipeline(tmp_path, events)

    await _tick(pipeline)

    assert "hegseth" not in {token for _, token, _ in rows}
    assert _bought(venue) == ["btc"]


@pytest.mark.asyncio
async def test_an_event_naming_two_assets_is_not_evaluated(tmp_path):
    pipeline, ctx, rows, venue, _ = _pipeline(
        tmp_path, [gamma_event("Bitcoin or Ethereum above $3,000 first?", "flip", 0.40)],
    )

    await _tick(pipeline)

    assert "flip" not in {token for _, token, _ in rows}


@pytest.mark.asyncio
async def test_discovery_makes_one_tagged_request_per_page_and_no_query(tmp_path):
    events = [gamma_event(f"Bitcoin above ${90 + i},000?", f"btc{i}", 0.20) for i in range(150)]
    pipeline, ctx, rows, venue, gamma = _pipeline(tmp_path, events)

    await _tick(pipeline)

    assert [(r["limit"], r["offset"]) for r in gamma.requests] == [(100, 0), (100, 100)]
    for request in gamma.requests:
        assert request["tag_slug"] == "crypto"
        assert "query" not in request
        assert (request["active"], request["closed"], request["order"]) == ("true", "false", "volume")


@pytest.mark.asyncio
async def test_discovery_stops_at_the_page_cap_with_a_logged_warning(tmp_path):
    # 21 full pages of events no hunter matches: the 21st is never fetched.
    events = [gamma_event(f"Weather event {i}", f"w{i}", 0.50) for i in range(2100)]
    pipeline, ctx, rows, venue, gamma = _pipeline(tmp_path, events)

    await _tick(pipeline)

    assert len(gamma.requests) == 20
    (warning,) = [p for level, _, p in rows if level == "HUNT-WARN"]
    assert warning["reason"] == "page_cap_reached"
    assert warning["events"] == 2000


@pytest.mark.asyncio
async def test_a_short_last_page_logs_no_page_cap_warning(tmp_path):
    events = [gamma_event(f"Weather event {i}", f"w{i}", 0.50) for i in range(150)]
    pipeline, ctx, rows, venue, gamma = _pipeline(tmp_path, events)

    await _tick(pipeline)

    assert "HUNT-WARN" not in [level for level, _, _ in rows]


@pytest.mark.asyncio
async def test_spot_and_volatility_are_fetched_once_per_asset_per_tick(tmp_path):
    events = [
        gamma_event("Bitcoin above $95,000?", "btc1", 0.40),
        gamma_event("Bitcoin above $96,000?", "btc2", 0.45),
        gamma_event("Solana above $150?", "sol", 0.40),
    ]
    spot_vol = FakeSpotVol(SPOTS)
    pipeline, ctx, rows, venue, _ = _pipeline(tmp_path, events, spot_vol=spot_vol)

    await _tick(pipeline)
    assert sorted(spot_vol.fetches) == ["BTCUSDT", "SOLUSDT"]

    await _tick(pipeline)
    assert sorted(spot_vol.fetches) == ["BTCUSDT", "BTCUSDT", "SOLUSDT", "SOLUSDT"]


@pytest.mark.asyncio
async def test_only_a_held_or_cooling_market_is_held_back(tmp_path):
    events = [
        gamma_event("Bitcoin above $95,000?", "held", 0.40),
        gamma_event("Ethereum above $3,000?", "cooling", 0.40),
        gamma_event("Solana above $150?", "thin", 0.60),   # EV 0.17 at fair 0.70: below MIN_EV
    ]
    pipeline, ctx, rows, venue, _ = _pipeline(tmp_path, events)
    pipeline.gate.record_exit_attempt({"token_id": "cooling"}, sold=True, reason="STOP-LOSS")

    await _tick(pipeline)
    assert _bought(venue) == ["held"]

    await _tick(pipeline, fair=0.90)            # "thin" now clears MIN_EV, the tick after its rejection

    # A skip row is written once per (status, reason), so look across both ticks.
    skipped = {token for level, token, _ in rows if level == "SCAN-SKIP"}
    assert skipped == {"held", "cooling"}
    assert _bought(venue) == ["held", "thin"]
