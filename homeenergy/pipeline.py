# --------------------------------------------------
# One update: SmartHub -> weather -> local database -> analysis -> forecast -> dashboard
# --------------------------------------------------

import json
from datetime import timedelta

import keyring

from . import analysis, dashboard, db, forecast, smarthub, weather
from .config import CONFIG, paths


def load_settings():
    p = paths()["settings"]
    return json.loads(p.read_text()) if p.exists() else None


def save_settings(s):
    paths()["settings"].write_text(json.dumps(s, indent=2))


def saved_password(username):
    return keyring.get_password(CONFIG["keyring_service"], username)


def remember_password(username, password):
    keyring.set_password(CONFIG["keyring_service"], username, password)


def forget_password(username):
    try:
        keyring.delete_password(CONFIG["keyring_service"], username)
    except keyring.errors.PasswordDeleteError:
        pass


def run(settings, password=None, log=print):
    """Download what's new, then rebuild the analysis and the dashboard. Returns the dashboard path."""
    p = paths()
    password = password or saved_password(settings["username"])
    if not password:
        raise smarthub.SmartHubError("no saved password: enter it on the settings page")

    con = db.connect(p["db"])
    try:
        since = db.last_reading(con)
        log("Downloading usage from SmartHub" + (f" (new since {since:%b %-d})" if since else " (full history)") + "...")
        hours = smarthub.download(settings, password, since=since, log=log)
        db.save_readings(con, hours)

        first = con.execute("SELECT min(ts)::DATE FROM readings").fetchall()[0][0]
        last_temp = con.execute("SELECT max(ts)::DATE FROM weather").fetchall()[0][0]
        log("Downloading outdoor temperatures (Open-Meteo)...")
        start = max(first, last_temp - timedelta(days=10)) if last_temp else first
        db.save_weather(con, weather.temperatures(settings["lat"], settings["lon"], start, settings["timezone"]))

        hourly = db.hourly(con)
        log(f"{len(hourly):,} hours, {hourly.index.min():%b %-d, %Y} to {hourly.index.max():%b %-d, %Y}")
        log("Looking for spikes, lasting changes and patterns; pricing every plan...")
        a = analysis.analyze(hourly)
        log("Forecasting (the first run trains on your data and can take a few minutes)...")
        ahead, flog, method = forecast.update(hourly, con, p["models"], log=log)
    finally:
        con.close()

    dashboard.write(dashboard.build(hourly, a, ahead, flog, method), p["dashboard"])
    log("Dashboard ready.")
    return p["dashboard"]
