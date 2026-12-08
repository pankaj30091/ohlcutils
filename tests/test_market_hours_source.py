import yaml

from ohlcutils import config


def _schedule(close_time):
    return [{"effective_date": "2026-12-07", "exchanges": {"NSE": {"FNO": {"close_time": close_time}}}}]


def _use_own_schedule(monkeypatch, close_time):
    monkeypatch.setattr(config, "_shared_market_hours_cache", None)
    monkeypatch.setattr(config.get_config(), "configs", {"market_hours": _schedule(close_time)})


def test_schedule_comes_from_tradingapi_config(tmp_path, monkeypatch):
    path = tmp_path / "tradingapi.yaml"
    path.write_text(yaml.safe_dump({"market_hours": _schedule("15:45:00")}), encoding="utf-8")
    monkeypatch.setenv("TRADINGAPI_CONFIG_PATH", str(path))
    _use_own_schedule(monkeypatch, "15:40:00")
    assert config.get_market_close_time("NFO", as_of="2026-12-08") == "15:45:00"


def test_expiring_index_contract_uses_index_expiry_close(monkeypatch):
    monkeypatch.delenv("TRADINGAPI_CONFIG_PATH", raising=False)
    _use_own_schedule(monkeypatch, "15:45:00")
    fno = config.get_config().configs["market_hours"][0]["exchanges"]["NSE"]["FNO"]
    fno["index_expiry_close_time"] = "15:30:00"
    close = config.get_market_close_time
    assert close("NSE", symbol="NIFTY_OPT_20261208_CALL_25000", as_of="2026-12-08") == "15:30:00"
    assert close("NSE", symbol="NIFTY_OPT_20261215_CALL_25000", as_of="2026-12-08") == "15:45:00"
    assert close("NSE", symbol="TCS_OPT_20261229_CALL_3000", as_of="2026-12-29") == "15:45:00"


def test_falls_back_to_ohlcutils_config(tmp_path, monkeypatch):
    for value in (None, str(tmp_path / "missing.yaml")):
        if value is None:
            monkeypatch.delenv("TRADINGAPI_CONFIG_PATH", raising=False)
        else:
            monkeypatch.setenv("TRADINGAPI_CONFIG_PATH", value)
        _use_own_schedule(monkeypatch, "15:40:00")
        assert config.get_market_close_time("NFO", as_of="2026-12-08") == "15:40:00"
