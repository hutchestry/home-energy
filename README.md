# Home Energy

A local dashboard for electric co-op members whose utility uses **NISC SmartHub** (built for Cobb EMC's
rate plans). Sign in once on a local web page, and the app:

1. downloads your hourly electricity use from SmartHub,
2. adds outdoor temperature for your town (Open-Meteo, free, no key),
3. stores both in a DuckDB database **on your computer**,
4. looks for unusual use, prices your use on every rate plan, trains a forecaster on your data,
5. builds a dashboard you open in your browser.

Nothing personal is in this repository, and the app sends nothing anywhere except your SmartHub login (to
SmartHub, over HTTPS) and your town (to Open-Meteo, for the weather).

## Install

Python 3.11 or newer.

```sh
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```sh
python -m homeenergy
```

This opens `http://127.0.0.1:8765`. Fill in the form:

| Field | Where to find it |
|---|---|
| SmartHub address | The address you sign in at, e.g. `https://cobbemc.smarthub.coop` |
| Username, password | Your SmartHub login |
| Account number | On your bill and on SmartHub's billing page |
| Service location number | In SmartHub, open **Usage Explorer** with your browser's developer tools on the **Network** tab, click the `poll` request, and copy `serviceLocationNumber` from its **Payload** |
| Town, state, time zone | For the weather; only the town is sent |

The first run downloads your full history (up to 5 years) and trains the forecaster, which takes a minute
or two. After that, **Update now** on the dashboard fetches only what's new.

### Daily updates

With **Remember the password** checked, the password is kept in your operating system's keychain
(macOS Keychain, Windows Credential Manager, or Secret Service on Linux) and this works without the page:

```sh
python -m homeenergy update
```

Schedule it with cron, launchd or Task Scheduler. Example crontab line (7:15 every morning):

```
15 7 * * * cd /path/to/home-energy && .venv/bin/python -m homeenergy update
```

## Where your data lives

| | |
|---|---|
| macOS | `~/Library/Application Support/HomeEnergy/` |
| Windows | `%APPDATA%\HomeEnergy\` |
| Linux | `~/.local/share/home-energy/` |

It holds `settings.json` (no password), `energy.duckdb`, `models/` and `dashboard.html`. Set
`HOME_ENERGY_DIR` to use another folder. Delete the folder to remove everything; remove the saved password
from your keychain under the service name `home-energy-smarthub`.

## What the dashboard shows

- **Monthly use by likely cause**: always-on use, cooling and heating (a degree-day fit on your first year),
  short high-power loads such as EV charging, and lasting changes in baseload.
- **Lasting changes**: a CUSUM detector on temperature-adjusted baseload finds periods when your
  always-on use moved and stayed there.
- **Forecast**: a 1D-CNN → Transformer model trained on your own data predicts the next 30 days. Each month's
  prediction is made from the data before that month and kept, so predicted-vs-actual is an honest check.
  With less than about 8 months of history, a degree-day model stands in.
- **Rate plans**: each complete month priced on Fixed, Standard, NiteFlex and SmartChoice (Cobb EMC 2026
  schedules, before taxes and the fuel adjustment), plus what moving high-power loads to after midnight
  would save.
- **Daily shape** by season, and how much of your use falls in NiteFlex's 1-9 pm on-peak window.

Limits: high-power loads are found as hours at least 5 kWh above that hour's 14-day median, so a load that
runs more than half of the days (for example nightly charging) becomes part of "normal". Rates are Cobb
EMC's; other co-ops' plans differ (`homeenergy/bills.py`).

## SmartHub access

SmartHub has no public API. The app uses the same requests SmartHub's own web page makes (the approach of
[electric-usage-downloader](https://github.com/tedpearson/electric-usage-downloader)), so it can stop
working if NISC changes them, or if your account requires multi-factor sign-in.

## Development

```sh
pip install pytest
python -m pytest tests       # synthetic data only: no network, no real meter data
```

## License

MIT, see [LICENSE](LICENSE).
