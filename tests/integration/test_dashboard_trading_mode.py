"""Integration: the dashboard's trading-mode toggle shows the operator's
recorded selection and changes it only when the operator toggles (#44).

Renders ui/dashboard.py with Streamlit's AppTest against a trades.db on
tmp_path. No network, no config/.env.
"""
import importlib
import sys
from types import SimpleNamespace
from pathlib import Path

import pytest

import store.writer as sw
import store.reader as sr

DASHBOARD = str(Path(__file__).resolve().parents[2] / "ui" / "dashboard.py")


def _streamlit_modules():
    """streamlit, plus the project modules that bind it at import time."""
    return [
        name for name in sys.modules
        if name.split(".")[0] == "streamlit" or name in ("core.bridge", "ui.components")
    ]


@pytest.fixture(scope="module")
def st():
    """The real streamlit, in place of conftest.py's mock, for this module."""
    mocked = {name: sys.modules.pop(name) for name in _streamlit_modules()}
    try:
        yield importlib.import_module("streamlit")
    finally:
        for name in _streamlit_modules():
            del sys.modules[name]
        sys.modules.update(mocked)


@pytest.fixture
def db(st, tmp_path, monkeypatch):
    path = str(tmp_path / "trades.db")
    # The developer's own config/.env must not reach the test.
    monkeypatch.setattr("core.runtime_env.load_dotenv", lambda *a, **k: False)
    monkeypatch.setattr("core.trading_config.load_dotenv", lambda *a, **k: False)
    monkeypatch.setattr(
        "trading.clob_venue.ClobVenue.from_config",
        lambda *a, **k: SimpleNamespace(cash=lambda: 0.0),
    )
    monkeypatch.delenv("WALLET_CONFIG_PATH", raising=False)
    monkeypatch.delenv("DEPLOYMENT_ENV", raising=False)
    monkeypatch.setenv("TRADES_DB_PATH", path)
    monkeypatch.setenv("TRADING_MODE", "dry_run")
    monkeypatch.setenv("POLYMARKET_PRIVATE_KEY", "0xtest")
    monkeypatch.setenv("POLYMARKET_PROXY_ADDRESS", "0xtest")
    st.cache_resource.clear()  # the bridge singleton
    sw.init_db(path)
    return path


def _configure(monkeypatch, mode):
    monkeypatch.setenv("TRADING_MODE", mode)


def _open_dashboard():
    """A new browser session."""
    from streamlit.testing.v1 import AppTest

    page = AppTest.from_file(DASHBOARD, default_timeout=30).run()
    assert not page.exception
    return page


def _rerun(page):
    """The session's next interaction."""
    # AppTest can't re-submit a single-select segmented_control as is.
    page.button_group[0].set_value([page.button_group[0].value])
    page.run()
    assert not page.exception


@pytest.mark.parametrize("configured, selected", [("live_run", False), ("dry_run", True)])
def test_a_new_session_shows_the_recorded_selection_and_leaves_it(db, monkeypatch, configured, selected):
    _configure(monkeypatch, configured)
    sw.write_live_trading_requested(db, selected)

    page = _open_dashboard()

    assert page.toggle[0].value is selected
    assert sr.read_live_trading_requested(db) is selected
    _rerun(page)
    assert sr.read_live_trading_requested(db) is selected


def test_toggling_changes_the_requested_mode(db):
    page = _open_dashboard()

    page.toggle[0].set_value(True)
    _rerun(page)
    assert sr.read_live_trading_requested(db) is True
    assert page.toggle[0].value is True

    page.toggle[0].set_value(False)
    _rerun(page)
    assert sr.read_live_trading_requested(db) is False
    assert page.toggle[0].value is False


@pytest.mark.parametrize("configured, live", [("live_run", True), ("dry_run", False)])
def test_without_a_recorded_selection_the_configured_mode_is_the_default(db, monkeypatch, configured, live):
    _configure(monkeypatch, configured)

    page = _open_dashboard()

    assert page.toggle[0].value is live
    assert sr.read_live_trading_requested(db) is live


def test_an_open_session_does_not_undo_a_selection_made_elsewhere(db):
    """Two sessions: the first one's next interaction must not write back
    the mode it was showing."""
    first = _open_dashboard()
    second = _open_dashboard()
    second.toggle[0].set_value(True)
    _rerun(second)

    _rerun(first)

    assert sr.read_live_trading_requested(db) is True
    assert first.toggle[0].value is True
