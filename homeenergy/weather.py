# --------------------------------------------------
# Outdoor temperature from Open-Meteo (free, no key)
# --------------------------------------------------
# Only a town-level point is sent (coordinates rounded to 2 decimals), never meter data or account details.

import json
import urllib.parse
import urllib.request
from datetime import date, timedelta

import pandas as pd


def _get(url, params):
    with urllib.request.urlopen(url + "?" + urllib.parse.urlencode(params), timeout=60) as resp:
        return json.load(resp)


STATES = dict(zip(
    "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND "
    "OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split(),
    ["Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut", "Delaware",
     "District of Columbia", "Florida", "Georgia", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas",
     "Kentucky", "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan", "Minnesota", "Mississippi",
     "Missouri", "Montana", "Nebraska", "Nevada", "New Hampshire", "New Jersey", "New Mexico", "New York",
     "North Carolina", "North Dakota", "Ohio", "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island",
     "South Carolina", "South Dakota", "Tennessee", "Texas", "Utah", "Vermont", "Virginia", "Washington",
     "West Virginia", "Wisconsin", "Wyoming"]))


def geocode(city, state):
    """(lat, lon, label) for a US town (state as GA or Georgia); coordinates rounded to about 1 km."""
    resp = _get("https://geocoding-api.open-meteo.com/v1/search",
                {"name": city, "count": 20, "language": "en", "format": "json", "countryCode": "US"})
    state = STATES.get(state.strip().upper(), state.strip()).lower()
    hits = [r for r in resp.get("results", []) if r.get("admin1", "").lower() == state]
    if not hits:
        raise ValueError(f"couldn't find {city}, {state}")
    r = hits[0]
    return round(r["latitude"], 2), round(r["longitude"], 2), f"{r['name']}, {r.get('admin1', '')}"


def _to_local(resp, tz):
    """Open-Meteo GMT hours -> local wall-clock hours (the two fall-back hours that land on 1 am are averaged)."""
    h = resp["hourly"]
    s = pd.Series(h["temperature_2m"], index=pd.to_datetime(h["time"]), dtype="float64").dropna()
    s.index = s.index.tz_localize("UTC").tz_convert(tz).tz_localize(None)
    return s.groupby(level=0).mean()


def temperatures(lat, lon, start, tz):
    """Hourly °F from start (a date) to now: the archive, with recent days (it lags ~5 days) from the forecast API."""
    common = {"latitude": lat, "longitude": lon, "hourly": "temperature_2m",
              "temperature_unit": "fahrenheit", "timezone": "GMT"}
    recent = _to_local(_get("https://api.open-meteo.com/v1/forecast",
                            {**common, "past_days": 92, "forecast_days": 1}), tz)
    archive = _to_local(_get("https://archive-api.open-meteo.com/v1/archive",
                             {**common, "start_date": str(start - timedelta(days=1)),
                              "end_date": str(date.today())}), tz)
    temps = archive.combine_first(recent)   # the archive wins where it has a value
    return temps[temps.index <= pd.Timestamp.now()]
