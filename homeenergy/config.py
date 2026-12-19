# --------------------------------------------------
# CONFIG: every tunable value lives here
# --------------------------------------------------
# Personal data (settings, meter readings, models, the dashboard) lives in data_dir(), outside the repo.

import os
import sys
from pathlib import Path

CONFIG = {
    "port": 8765,                           # local web page: http://127.0.0.1:8765
    "keyring_service": "home-energy-smarthub",
    "default_api_url": "https://cobbemc.smarthub.coop",
    "default_timezone": "America/New_York",
    "smarthub": {
        "chunk_days": 45,                   # SmartHub's limit per request
        "max_years": 5,                     # first download: go back at most this far
        "overlap_days": 14,                 # later downloads: re-fetch this many days (late corrections)
    },
    "analysis": {
        "balance_f": 65,                    # degree days are counted from this daily mean temperature
        "reference_days": 365,              # normal behavior is learned from the first year of data
        "spikes": {"baseline_days": 14, "min_days": 7, "threshold_kwh": 5},
        "shifts": {"lowest_hours": 4, "k": 1.0, "h": 8.0, "flag_kw": 0.4},
        "seasons": {"winter": [12, 1, 2], "spring": [3, 4, 5], "summer": [6, 7, 8, 9], "fall": [10, 11]},
    },
    "forecast": {
        "window": 90,                       # input: past days
        "horizon": 30,                      # output: next days
        "val_days": 60,                     # the last 60 days before a cutoff pick the best epoch
        "min_days": 240,                    # less history than this: degree-day forecast instead of the model
        "backfill_months": 3,               # first run: log predictions for this many past months too
        "normal_window_days": 7,            # normal temperature: average within +/- this many days of the date
        "model": {"d_model": 32, "kernel": 3, "patch": 3, "heads": 4, "layers": 2, "dropout": 0.1,
                  "head_hidden": 64, "level_steps": 28},
        "train": {"seeds": [0, 1, 2], "epochs": 100, "patience": 15, "batch_size": 32,
                  "lr": 5e-4, "weight_decay": 1e-4},
    },
    "dashboard": {
        "on_peak_hours": list(range(13, 21)),   # NiteFlex on-peak: 1-9 pm
        "summer_months": [6, 7, 8, 9],
        "unusual_pct": 10,                  # a month this far from typical is called higher or lower
        "weather_pct": 5,                   # weather is mentioned when it moved use by this much
        "months_shown": 24,
        "days_shown": 60,
        "shape_days": 28,                   # predicted days are spread over hours like the 28 days before
    },
}


def data_dir() -> Path:
    """Per-user folder for settings, the database, models and the dashboard (HOME_ENERGY_DIR overrides)."""
    if os.environ.get("HOME_ENERGY_DIR"):
        path = Path(os.environ["HOME_ENERGY_DIR"])
    elif sys.platform == "darwin":
        path = Path.home() / "Library" / "Application Support" / "HomeEnergy"
    elif sys.platform == "win32":
        path = Path(os.environ.get("APPDATA", Path.home())) / "HomeEnergy"
    else:
        path = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "home-energy"
    path.mkdir(parents=True, exist_ok=True)
    return path


def paths() -> dict:
    d = data_dir()
    return {"settings": d / "settings.json", "db": d / "energy.duckdb", "models": d / "models",
            "dashboard": d / "dashboard.html", "log": d / "update.log"}
