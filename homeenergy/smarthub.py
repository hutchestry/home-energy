# --------------------------------------------------
# SmartHub (NISC) usage download
# --------------------------------------------------
# SmartHub has no public API: these are the endpoints its own web page calls (the same flow as
# github.com/tedpearson/electric-usage-downloader). They can change without notice.

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

from .config import CONFIG


class SmartHubError(Exception):
    pass


def _post(url, body, headers):
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        raise SmartHubError(f"SmartHub answered HTTP {e.code} for {urllib.parse.urlparse(url).path}") from None


def check_api_url(api_url):
    u = urllib.parse.urlparse(api_url)
    if u.scheme != "https" or not u.hostname:
        raise SmartHubError("the SmartHub address must start with https://")
    return f"https://{u.hostname}"


def login(api_url, username, password):
    """Return a bearer token. The password goes only to the SmartHub address over HTTPS."""
    form = urllib.parse.urlencode({"userId": username, "password": password}).encode()
    resp = _post(f"{check_api_url(api_url)}/services/oauth/auth/v2", form,
                 {"Content-Type": "application/x-www-form-urlencoded"})
    token = resp.get("authorizationToken")
    if not token:
        raise SmartHubError("login failed: check the username and password")
    return token


def fetch(s, token, start, end):
    """{local wall-clock hour: kWh} between two datetimes (at most 45 days apart)."""
    body = json.dumps({
        "timeFrame": "HOURLY", "userId": s["username"], "screen": "USAGE_EXPLORER",
        "includeDemand": False, "serviceLocationNumber": s["service_location"],
        "accountNumber": s["account"], "industries": ["ELECTRIC"],
        "startDateTime": int(start.timestamp() * 1000), "endDateTime": int(end.timestamp() * 1000),
    }).encode()
    headers = {"Authorization": f"Bearer {token}", "x-nisc-smarthub-username": s["username"],
               "Content-Type": "application/json"}
    url = f"{check_api_url(s['api_url'])}/services/secured/utility-usage/poll"

    for _ in range(10):                     # the data is prepared in the background: repeat until COMPLETE
        resp = _post(url, body, headers)
        if resp.get("status") == "COMPLETE":
            break
        time.sleep(1)
    else:
        raise SmartHubError("SmartHub never finished preparing the data")

    # x is the local wall-clock time written as if it were UTC, so reading it as UTC gives local time.
    # A repeated hour (daylight saving fall-back) is averaged.
    per_hour = {}
    for entry in (resp.get("data") or {}).get("ELECTRIC", []):
        if entry.get("type") != "USAGE":
            continue
        for series in entry["series"]:
            for p in series["data"]:
                if p.get("y") is not None:
                    ts = datetime.fromtimestamp(p["x"] / 1000, timezone.utc).replace(tzinfo=None)
                    per_hour.setdefault(ts, []).append(p["y"])
    return {ts: sum(v) / len(v) for ts, v in per_hour.items()}


def download(s, password, since=None, log=print):
    """
    Hourly kWh from SmartHub, newest first in 45-day chunks.
    since=None (first run): go back until SmartHub has no more data (at most max_years).
    since=a date: re-fetch from overlap_days before it.
    """
    cfg = CONFIG["smarthub"]
    token = login(s["api_url"], s["username"], password)
    end = datetime.now().replace(hour=23, minute=59, second=0, microsecond=0)
    stop = (since - timedelta(days=cfg["overlap_days"]) if since is not None
            else end - timedelta(days=365 * cfg["max_years"]))
    hours, had_data = {}, False
    while end > stop:
        start = max(end - timedelta(days=cfg["chunk_days"]) + timedelta(minutes=1), stop)
        chunk = fetch(s, token, start, end)
        log(f"  {start:%Y-%m-%d} to {end:%Y-%m-%d}: {len(chunk)} hours")
        if not chunk and had_data and since is None:
            break                           # reached the start of the history
        had_data |= bool(chunk)
        hours.update(chunk)
        end = start - timedelta(minutes=1)
    if not hours:
        raise SmartHubError("no usage returned: check the account and service location numbers")
    return hours
