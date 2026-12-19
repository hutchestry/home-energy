# --------------------------------------------------
# Local DuckDB database (in the user's data folder, never in the repo)
# --------------------------------------------------
#   readings      ts, kwh        hourly meter readings from SmartHub
#   weather       ts, temp_f     hourly outdoor temperature, local time
#   forecast_log  month, date, forecast_kwh, data_through, logged_on   one frozen prediction per month

import duckdb
import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS readings (ts TIMESTAMP PRIMARY KEY, kwh DOUBLE);
CREATE TABLE IF NOT EXISTS weather  (ts TIMESTAMP PRIMARY KEY, temp_f DOUBLE);
CREATE TABLE IF NOT EXISTS forecast_log (month VARCHAR, date DATE, forecast_kwh DOUBLE,
                                         data_through DATE, logged_on DATE, PRIMARY KEY (month, date));
"""


def connect(path):
    db = duckdb.connect(str(path))
    db.execute(SCHEMA)
    return db


def upsert(db, table, df):
    """Insert rows, replacing any with the same key (re-downloaded hours replace older values)."""
    if len(df):
        db.register("new_rows", df)
        db.execute(f"INSERT OR REPLACE INTO {table} SELECT * FROM new_rows")
        db.unregister("new_rows")


def save_readings(db, hours):
    upsert(db, "readings", pd.DataFrame({"ts": list(hours), "kwh": list(hours.values())}))


def save_weather(db, temps):
    upsert(db, "weather", pd.DataFrame({"ts": temps.index, "temp_f": temps.to_numpy()}))


def last_reading(db):
    return db.execute("SELECT max(ts) FROM readings").fetchall()[0][0]


def hourly(db):
    """
    One row per local clock hour from the first to the last reading: kwh, temp_f, filled.
    Missing hours (spring-forward 2 am, short meter gaps) get the midpoint of the nearest readings.
    """
    r = db.execute("SELECT ts, kwh FROM readings ORDER BY ts").df().set_index("ts").kwh
    w = db.execute("SELECT ts, temp_f FROM weather ORDER BY ts").df().set_index("ts").temp_f
    grid = pd.date_range(r.index.min(), r.index.max(), freq="h", name="ts")
    kwh = r.reindex(grid)
    h = pd.DataFrame({"kwh": kwh, "filled": kwh.isna()})
    h["kwh"] = h.kwh.fillna((kwh.ffill() + kwh.bfill()) / 2)
    h["temp_f"] = w.reindex(grid.union(w.index)).interpolate(limit_direction="both").reindex(grid)
    return h
