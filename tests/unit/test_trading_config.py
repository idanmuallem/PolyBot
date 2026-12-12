"""Tests for entry_k validation and the deprecated WANG_LAMBDA env-var guard
(see core/trading_config.py, added with the entry-side Wang redesign)."""
import logging

import pytest

from core.trading_config import TradingConfig, DEFAULT_ENTRY_K


@pytest.fixture(autouse=True)
def _hermetic_env(monkeypatch):
    # from_env() calls load_dotenv("config/.env"), which would re-inject a
    # developer's leftover WANG_LAMBDA and flip the warning
    # assertions below. Each test sets exactly the env it needs.
    monkeypatch.setattr("core.trading_config.load_dotenv", lambda *a, **k: None)
    for key in ("WANG_LAMBDA", "ENTRY_K", "MODEL_WEIGHT"):
        monkeypatch.delenv(key, raising=False)


# ── entry_k range validation (__post_init__) ────────────────────────────────

def test_entry_k_in_range_is_preserved():
    assert TradingConfig(trading_mode="dry_run", entry_k=0.3).entry_k == 0.3
    assert TradingConfig(trading_mode="dry_run", entry_k=0.0).entry_k == 0.0
    assert TradingConfig(trading_mode="dry_run", entry_k=1.0).entry_k == 1.0


def test_entry_k_above_one_is_clamped(caplog):
    with caplog.at_level(logging.WARNING):
        cfg = TradingConfig(trading_mode="dry_run", entry_k=1.5)
    assert cfg.entry_k == 1.0
    assert "entry_k" in caplog.text.lower()


def test_entry_k_below_zero_is_clamped(caplog):
    # The dangerous case: a leftover WANG_LAMBDA=-0.75 mis-mapped onto
    # entry_k. The blend would treat k<=0 as total deference to the market
    # (brain ignored); clamping to 0.0 makes that explicit and logged rather than
    # silent.
    with caplog.at_level(logging.WARNING):
        cfg = TradingConfig(trading_mode="dry_run", entry_k=-0.75)
    assert cfg.entry_k == 0.0
    assert "entry_k" in caplog.text.lower()


# ── deprecated WANG_LAMBDA env-var guard (from_env) ─────────────────────────

def test_from_env_warns_on_leftover_wang_lambda(monkeypatch, caplog):
    monkeypatch.setenv("WANG_LAMBDA", "-0.75")
    monkeypatch.delenv("ENTRY_K", raising=False)
    with caplog.at_level(logging.WARNING):
        cfg = TradingConfig.from_env()
    # Falls back to the ENTRY_K default, does NOT translate the old value.
    assert cfg.entry_k == DEFAULT_ENTRY_K
    assert "WANG_LAMBDA" in caplog.text


def test_from_env_prefers_entry_k_and_no_warning(monkeypatch, caplog):
    monkeypatch.setenv("WANG_LAMBDA", "-0.75")
    monkeypatch.setenv("ENTRY_K", "0.4")
    with caplog.at_level(logging.WARNING):
        cfg = TradingConfig.from_env()
    assert cfg.entry_k == 0.4
    # ENTRY_K is set, so the deprecation warning must NOT fire.
    assert "no longer used" not in caplog.text


def test_from_env_no_wang_lambda_no_warning(monkeypatch, caplog):
    monkeypatch.delenv("WANG_LAMBDA", raising=False)
    monkeypatch.delenv("ENTRY_K", raising=False)
    with caplog.at_level(logging.WARNING):
        cfg = TradingConfig.from_env()
    assert cfg.entry_k == DEFAULT_ENTRY_K
    assert "WANG_LAMBDA" not in caplog.text


# ── one daily budget, flat stake (#83) ──────────────────────────────────────

_REMOVED_SETTINGS = {
    "bankroll_usd": "BANKROLL_USD",
    "kelly_fraction": "KELLY_FRACTION",
    "crypto_daily_limit_usd": "CRYPTO_DAILY_LIMIT_USD",
    "crypto_max_daily_trades": "CRYPTO_MAX_DAILY_TRADES",
    "pricing_mode": "PRICING_MODE",
    "model_weight": "MODEL_WEIGHT",
}


def test_default_config_logs_no_strategy_budget_warning(monkeypatch, tmp_path, caplog):
    for env_name in _REMOVED_SETTINGS.values():
        monkeypatch.delenv(env_name, raising=False)
    path = tmp_path / "config.json"
    path.write_text("{}")
    with caplog.at_level(logging.WARNING):
        TradingConfig.from_env()
        TradingConfig.from_file(str(path))
    assert caplog.text == ""


def test_removed_sizing_and_budget_settings_are_not_read(monkeypatch, tmp_path):
    """Kelly sizing, the per-strategy limits, pricing_mode and model_weight
    are gone: an env or config.json that still sets them loads, and the
    values go nowhere."""
    for env_name in _REMOVED_SETTINGS.values():
        monkeypatch.setenv(env_name, "1")
    from_env = TradingConfig.from_env()

    path = tmp_path / "config.json"
    path.write_text('{"bankroll_usd": 1, "kelly_fraction": 1, "crypto_daily_limit_usd": 1, '
                    '"crypto_max_daily_trades": 1, "pricing_mode": "legacy", '
                    '"model_weight": 1, "max_bet_size_usd": 7}')
    from_file = TradingConfig.from_file(str(path))

    for name in _REMOVED_SETTINGS:
        assert not hasattr(from_env, name)
        assert not hasattr(from_file, name)
    assert from_file.max_bet_size_usd == 7.0


def test_leftover_arbitrage_settings_are_ignored(monkeypatch, tmp_path):
    """An env or config.json that still sets the removed arbitrage fields loads."""
    monkeypatch.setenv("ENABLE_ARBITRAGE", "true")
    monkeypatch.setenv("ARBITRAGE_DAILY_LIMIT_USD", "50")
    cfg = TradingConfig.from_env()
    assert not hasattr(cfg, "enable_arbitrage")

    path = tmp_path / "config.json"
    path.write_text('{"enable_arbitrage": true, "arbitrage_daily_limit_usd": 50, "min_ev": 0.4}')
    assert TradingConfig.from_file(str(path)).min_ev == 0.4
