# Synthetic-data tests: no network, no real meter data. Run: python -m pytest tests
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from homeenergy import analysis, dashboard, db, forecast, smarthub
from homeenergy.config import CONFIG


@pytest.fixture
def house():
    """Two years of a made-up house: weather-driven use, EV-like spikes twice a week from month 18, and a
    +0.8 kW steady load for 60 days."""
    rng = np.random.default_rng(0)
    ts = pd.date_range("2024-01-01", "2025-12-15 23:00", freq="h")
    doy, hour = ts.dayofyear.to_numpy(), ts.hour.to_numpy()
    temp = 62 - 20 * np.cos(2 * np.pi * (doy - 20) / 365) - 8 * np.cos(2 * np.pi * (hour - 15) / 24) + rng.normal(0, 3, len(ts))
    kwh = 0.8 + 0.06 * np.clip(temp - 65, 0, None) + 0.05 * np.clip(65 - temp, 0, None) + 0.3 * (hour >= 17) + rng.gamma(2, 0.1, len(ts))
    ev = (ts >= "2025-06-01") & (hour == 19) & ts.dayofweek.isin([1, 5])
    kwh += np.where(ev, 9.0, 0)
    kwh += np.where((ts >= "2025-03-01") & (ts < "2025-04-30"), 0.8, 0)
    return pd.DataFrame({"kwh": kwh, "temp_f": temp}, index=ts)


def test_full_pipeline(house, tmp_path, monkeypatch):
    monkeypatch.setitem(CONFIG["forecast"]["train"], "epochs", 2)            # fast; quality isn't tested here
    monkeypatch.setitem(CONFIG["forecast"]["train"], "seeds", [0])
    con = db.connect(tmp_path / "t.duckdb")
    db.save_readings(con, dict(zip(house.index.to_pydatetime(), house.kwh)))
    db.save_weather(con, house.temp_f)
    hourly = db.hourly(con)
    assert len(hourly) == len(house) and not hourly.filled.any()

    a = analysis.analyze(hourly)
    assert len(a.sessions) > 40                                   # the EV-like spikes
    assert ((a.changes["from"] >= "2025-02-15") & (a.changes["from"] <= "2025-03-15")).any()   # the steady load
    assert set(a.shape) == {"winter", "spring", "summer", "fall"}

    ahead, flog, method = forecast.update(hourly, con, tmp_path / "models", log=lambda *_: None)
    assert method == "model" and len(ahead) == 30 and np.isfinite(ahead.forecast_kwh).all()
    assert set(flog.month) == {"2025-09", "2025-10", "2025-11", "2025-12"}    # backfill + current month
    assert {p.name for p in (tmp_path / "models").glob("*.pt")} == {"daily-2025-12-s0.pt"}

    data = dashboard.build(hourly, a, ahead, flog, method)
    assert {s["topic"] for s in data["signals"]} >= {"Last month", "Looking ahead", "Rate plan", "High-power loads"}
    dashboard.write(data, tmp_path / "d.html")
    assert "/*DATA*/null" not in (tmp_path / "d.html").read_text()


def test_short_history_uses_degree_days(house, tmp_path):
    con = db.connect(tmp_path / "t.duckdb")
    short = house["2025-08-01":]
    db.save_readings(con, dict(zip(short.index.to_pydatetime(), short.kwh)))
    db.save_weather(con, short.temp_f)
    hourly = db.hourly(con)
    ahead, flog, method = forecast.update(hourly, con, tmp_path / "models", log=lambda *_: None)
    assert method == "degree-day" and len(ahead) == 30
    dashboard.build(hourly, analysis.analyze(hourly), ahead, flog, method)


def test_last_reading_then_save(tmp_path):
    # DuckDB 2: a partly fetched result blocks the connection, so lookups must read their result fully
    con = db.connect(tmp_path / "t.duckdb")
    assert db.last_reading(con) is None
    db.save_readings(con, {datetime(2025, 1, 1, 0): 1.0})
    assert db.last_reading(con) == datetime(2025, 1, 1, 0)
    db.save_readings(con, {datetime(2025, 1, 1, 1): 2.0})


def test_gap_and_dst_fill(tmp_path):
    con = db.connect(tmp_path / "t.duckdb")
    hours = {datetime(2025, 3, 9, h): 1.0 + h for h in (0, 1, 3, 4)}        # 2 am missing (spring forward)
    db.save_readings(con, hours)
    db.save_weather(con, pd.Series([50.0, 52.0], index=pd.to_datetime(["2025-03-09 00:00", "2025-03-09 04:00"])))
    h = db.hourly(con)
    assert h.loc["2025-03-09 02:00", "kwh"] == 3.0 and h.loc["2025-03-09 02:00", "filled"]
    assert h.temp_f.notna().all()


def test_smarthub_parsing(monkeypatch):
    x = lambda *a: int(datetime(*a, tzinfo=timezone.utc).timestamp() * 1000)
    resp = {"status": "COMPLETE", "data": {"ELECTRIC": [
        {"type": "USAGE", "series": [{"name": "m", "data": [{"x": x(2025, 11, 2, 1), "y": 2.0},
                                                            {"x": x(2025, 11, 2, 1), "y": 3.0},   # DST repeat
                                                            {"x": x(2025, 11, 2, 2), "y": None}]}]},
        {"type": "COST", "series": []}]}}
    monkeypatch.setattr(smarthub, "_post", lambda *a: resp)
    s = {"api_url": "https://example.smarthub.coop", "username": "u", "account": "1", "service_location": "2"}
    assert smarthub.fetch(s, "token", datetime(2025, 11, 1), datetime(2025, 11, 3)) == {datetime(2025, 11, 2, 1): 2.5}


def test_api_url_must_be_https():
    with pytest.raises(smarthub.SmartHubError):
        smarthub.check_api_url("http://example.smarthub.coop")
    assert smarthub.check_api_url("https://example.smarthub.coop/ui/#/x") == "https://example.smarthub.coop"
