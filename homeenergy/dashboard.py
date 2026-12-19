# --------------------------------------------------
# Dashboard: tiles, signals and chart data -> one self-contained HTML page
# --------------------------------------------------

import json
from importlib import resources

import numpy as np
import pandas as pd

from .bills import PLANS, all_bills, monthly_summary
from .config import CONFIG

PARTS = ["kwh", "base", "cooling", "heating", "EV-like spikes", "lasting change", "other"]


def predicted_hours(hourly, month_log):
    """Daily predictions -> hours, using the hour-of-day shape of the 28 days before the month."""
    start = month_log.date.min()
    before = hourly.kwh[start - pd.Timedelta(days=CONFIG["dashboard"]["shape_days"]):start - pd.Timedelta(hours=1)]
    share = before.groupby(before.index.hour).mean().reindex(range(24)).fillna(before.mean())
    share = (share / share.sum()).to_numpy()
    ts = pd.date_range(start, periods=24 * len(month_log), freq="h")
    return pd.DataFrame({"ts": ts, "kwh": np.repeat(month_log.forecast_kwh.to_numpy(), 24) * np.tile(share, len(month_log))})


def build(hourly, a, ahead, flog, method):
    cfg = CONFIG["dashboard"]
    plans = list(PLANS)
    signals = []

    def signal(topic, level, title, text, action=None):
        signals.append({"topic": topic, "level": level, "title": title, "text": text, "action": action})

    # ---------- months, bills, predictions ----------
    days = a.breakdown
    monthly = days.resample("MS").sum()
    monthly["temp_f"] = days.temp_f.resample("MS").mean()
    monthly = monthly[days.kwh.resample("MS").count() >= 28]
    last_day = hourly.index.max().normalize()
    current = pd.Period(last_day + pd.Timedelta(days=1), "M")
    meter = hourly.kwh.rename("kwh").reset_index()

    predicted = {}
    flog = flog.assign(date=pd.to_datetime(flog.date))
    for month, g in flog.groupby("month"):
        m = pd.Period(month, "M")
        hist = pd.concat([meter[meter.ts < g.date.min()], predicted_hours(hourly, g)], ignore_index=True)
        predicted[m] = all_bills(monthly_summary(hist)).loc[m]
    predicted = pd.DataFrame(predicted).T.astype(float)
    actual = a.bills
    tracking = pd.DataFrame({"predicted": predicted.kwh if len(predicted) else pd.Series(dtype=float)})
    tracking["actual"] = actual.kwh.reindex(tracking.index)
    tracking["miss"] = 100 * (tracking.predicted / tracking.actual - 1)
    done = tracking.dropna(subset=["actual"])
    mean_miss = done.miss.abs().mean() if len(done) else None
    month_to_date = hourly.kwh[current.start_time:].sum()

    # ---------- signals ----------
    if len(monthly):
        last = monthly.iloc[-1]
        name = f"{last.name:%B}"
        same = monthly[(monthly.index.month == last.name.month) & (monthly.index < last.name)]
        if len(same):
            typical = same.kwh.mean()
            pct = 100 * (last.kwh / typical - 1)
            weather_now, weather_typ = last.cooling + last.heating, (same.cooling + same.heating).mean()
            parts = []
            if abs(weather_now - weather_typ) >= cfg["weather_pct"] / 100 * typical:
                kind = "air conditioning" if last.cooling >= last.heating else "heating"
                parts.append(f"{'hotter' if kind == 'air conditioning' else 'colder'} weather likely added about "
                             f"{weather_now - weather_typ:,.0f} kWh of {kind}" if weather_now > weather_typ else
                             f"milder weather likely saved about {weather_typ - weather_now:,.0f} kWh")
            else:
                parts.append("the weather was about typical")
            if last["EV-like spikes"] > 0:
                parts.append(f"short high-power loads like EV charging used about {last['EV-like spikes']:,.0f} kWh")
            if last["lasting change"] > 0:
                parts.append(f"a steady extra load added about {last['lasting change']:,.0f} kWh")
            direction = ("higher than" if pct >= cfg["unusual_pct"] else "lower than" if pct <= -cfg["unusual_pct"]
                         else "about the same as")
            text = "; ".join(parts)
            signal("Last month", "warning" if pct >= cfg["unusual_pct"] else "info",
                   f"{name} use was {direction} a typical {name}",
                   f"{last.kwh:,.0f} kWh, {pct:+.0f}% vs the {len(same)}-year {name} average of {typical:,.0f} kWh. "
                   f"{text[0].upper() + text[1:]}.")
            last_note = f"{pct:+.0f}% vs a typical {name}"
        else:
            signal("Last month", "info", f"{name}: {last.kwh:,.0f} kWh",
                   f"This is the first {name} in your data, so there's nothing to compare it with yet.")
            last_note = "first one in your data"

        summers = monthly[monthly.index.month.isin(cfg["summer_months"])]
        if len(summers):
            year = summers.index.year.max()
            this, prev = summers[summers.index.year == year], summers[summers.index.year == year - 1]
            if len(this) == len(cfg["summer_months"]) and len(prev) == len(cfg["summer_months"]):
                pct = 100 * (this.kwh.sum() / prev.kwh.sum() - 1)
                cooling_day = this.cooling.sum() / this.index.days_in_month.to_numpy().sum()
                peak_cooling = a.on_peak.on_peak_cooling.reindex(this.index).mean()
                extra = this["lasting change"].clip(lower=0).sum() + this["EV-like spikes"].sum()
                signal("Summer recap", "warning" if pct >= cfg["unusual_pct"] else "info",
                       f"Summer {year} use was {'high' if pct >= cfg['unusual_pct'] else 'about normal'}",
                       f"{this.kwh.sum():,.0f} kWh from June to September, {pct:+.0f}% vs summer {year - 1}. "
                       f"Air conditioning likely used about {cooling_day:.0f} kWh a day, about {peak_cooling:.0f} kWh "
                       "of it between 1 and 9 pm. "
                       + (f"High-power loads and steady extra load added about {extra:,.0f} kWh more." if extra > 0 else ""),
                       "reduce use between 1 and 9 pm: pre-cool the house before 1 pm, raise the thermostat 2-3 °F "
                       "in the afternoon, and run the dryer and dishwasher after 9 pm.")

    week_ahead, month_ahead = ahead.forecast_kwh[:7].sum(), ahead.forecast_kwh.sum()
    week_before = days.kwh[-7:].sum()
    temp_change = ahead.normal_temp_f[:7].mean() - days.temp_f[-7:].mean()
    accuracy = f" (typically within ±{mean_miss:.0f}%)" if mean_miss is not None else ""
    signal("Looking ahead", "info", f"About {week_ahead:,.0f} kWh expected over the next 7 days",
           f"That's {100 * (week_ahead / week_before - 1):+.0f}% vs the last 7 days ({week_before:,.0f} kWh). "
           f"Normal temperatures for the week are {abs(temp_change):.0f} °F {'colder' if temp_change < 0 else 'warmer'} "
           f"than the last 7 days. The next 30 days: about {month_ahead:,.0f} kWh{accuracy}.")

    now_bills = None
    if current in predicted.index:
        now_bills = predicted.loc[current, plans].astype(float).sort_values()
        signal("This month's bill", "info",
               f"{current.start_time:%B} is predicted at about {predicted.loc[current, 'kwh']:,.0f} kWh",
               "Estimated bill by plan: " + ", ".join(f"{p} ${v:,.0f}" for p, v in now_bills.items())
               + f" (before taxes and fees). Use so far this month: {month_to_date:,.0f} kWh.")

    if len(done):
        r = done.iloc[-1]
        signal("Forecast check", "good" if abs(r.miss) <= max(mean_miss, 5) else "warning",
               f"The {done.index[-1].start_time:%B} prediction was {abs(r.miss):.0f}% too {'high' if r.miss > 0 else 'low'}",
               f"Predicted {r.predicted:,.0f} kWh, actual {r.actual:,.0f} kWh. Over the {len(done)} month"
               f"{'s' * (len(done) > 1)} tracked so far the forecast missed by {mean_miss:.0f}% on average. "
               "A miss usually means use changed in a way the past didn't show (new loads, unusual weather).")

    if len(a.on_peak):
        recent = a.on_peak.iloc[-1]
        gap = PLANS["NiteFlex"]["on_peak"] - PLANS["NiteFlex"]["off_peak"]
        signal("Time of use", "info",
               f"{recent.share:.0f}% of your use in {recent.name:%B} was between 1 and 9 pm",
               f"On NiteFlex those hours cost {100 * PLANS['NiteFlex']['on_peak']:.0f}¢ per kWh; after 9 pm "
               f"{100 * PLANS['NiteFlex']['off_peak']:.1f}¢, and midnight to 6 am is cheapest. "
               f"Every kWh moved out of 1-9 pm saves about {100 * gap:.1f}¢.",
               "run laundry and the dishwasher after 9 pm.")

    s = a.sessions
    if len(monthly) and len(s):
        month_s = s[s.start.dt.to_period("M") == monthly.index[-1].to_period("M")]
        if len(month_s):
            nf = PLANS["NiteFlex"]
            peak = month_s.start.dt.hour.isin(cfg["on_peak_hours"]).sum()
            typical_kwh = s.kwh.median()
            signal("High-power loads", "good" if peak == 0 else "warning",
                   f"{len(month_s)} high-power sessions in {monthly.index[-1]:%B} (like EV charging), "
                   f"{'none' if peak == 0 else peak} started between 1 and 9 pm",
                   f"About {month_s.kwh.sum():,.0f} kWh above normal. On NiteFlex a typical {typical_kwh:.0f} kWh "
                   f"session costs ${typical_kwh * nf['super_off']:.2f} after midnight vs "
                   f"${typical_kwh * nf['on_peak']:.2f} between 1 and 9 pm.",
                   None if peak == 0 else "if it's a car charger, set it to start at midnight.")

    seg, changes = a.segments, a.changes
    now = seg.iloc[-1]
    if now.lasting:
        signal("Unusual use", "warning" if now.kw > 0 else "info",
               f"Your always-on use is {'up' if now.kw > 0 else 'down'} about {abs(now.kw):.1f} kW since {now['from']:%b %-d}",
               f"That's more than the weather explains, about {24 * abs(now.kw):.0f} kWh a day.",
               "look for something left running: a fan set to 'On', a space heater, a dehumidifier, an old fridge."
               if now.kw > 0 else None)
    elif len(changes):
        ended = changes.iloc[-1]
        signal("Unusual use", "good", f"Your always-on use is back to normal since {now['from']:%b %-d}",
               f"The steady change from {ended['from']:%b %-d, %Y} to {ended['to']:%b %-d, %Y} "
               f"({ended.kw:+.1f} kW) is gone.")
    past = changes[changes.to < now["from"]] if now.lasting else changes
    if len(past):
        spans = "; ".join(f"{r['from']:%b %Y} to {r['to']:%b %Y} ({r.kw:+.2f} kW)" for _, r in past.iterrows())
        signal("Unusual use", "info", f"{len(past)} past lasting change{'s' * (len(past) > 1)} in your use",
               f"{spans}. See the table at the bottom.", "think back to what was running, or not, in those periods.")

    last12 = actual[plans].tail(12)
    best = last12.sum().idxmin()
    if len(last12) >= 12:
        costs = last12.sum().sort_values()
        saving = costs["Fixed"] - costs.iloc[0]
        diff = (last12[best] - last12["Fixed"])
        lose = [f"{m.start_time:%b}" for m, v in diff.items() if v > 0]
        moved = a.bills_moved[plans].tail(12).sum()
        text = (f"Based on your last 12 complete months. {best} is cheaper than Fixed in {12 - len(lose)} of 12 months"
                + (f"; it costs a little more in {', '.join(lose)}." if lose and best != "Fixed" else "."))
        if len(s) and moved.idxmin() != best:
            text += (f" If your high-power loads (like EV charging) ran after midnight instead, {moved.idxmin()} "
                     f"would be cheapest, about ${moved.min():,.0f} a year.")
        signal("Rate plan", "info",
               f"{best} would have been your cheapest plan" + (f", about ${saving:,.0f} a year less than Fixed"
                                                               if best != "Fixed" else ""),
               text + " Plans are 12-month commitments.")

    # ---------- tiles and charts ----------
    m = monthly.tail(cfg["months_shown"])
    chart_monthly = [{"month": f"{t:%Y-%m-%d}", "label": f"{t:%B %Y}",
                      **{k: round(float(r[k]), 0) for k in PARTS}} for t, r in m.iterrows()]
    hist = hourly.resample("D").agg({"kwh": "sum", "temp_f": "mean"}).tail(cfg["days_shown"])
    ahead_shown = ahead[ahead.index > hist.index[-1]]
    chart_daily = ([{"date": f"{t:%Y-%m-%d}", "label": f"{t:%a, %b %d}", "actual": round(r.kwh, 1), "forecast": None,
                     "temp": round(r.temp_f, 0)} for t, r in hist.iterrows()]
                   + [{"date": f"{t:%Y-%m-%d}", "label": f"{t:%a, %b %d}", "actual": None,
                       "forecast": round(r.forecast_kwh, 1), "temp": round(r.normal_temp_f, 0)}
                      for t, r in ahead_shown.iterrows()])
    groups = []
    if now_bills is not None:
        groups.append({"title": f"{current.start_time:%B %Y}, estimate", "costs": now_bills.round(0).to_dict()})
    if len(last12):
        span = f"{last12.index[0].start_time:%b %Y} to {last12.index[-1].start_time:%b %Y}"
        groups.append({"title": f"Last {len(last12)} months ({span}), actual use", "costs": last12.sum().round(0).to_dict()})
        if len(s):
            groups.append({"title": "Same months, high-power loads moved to after midnight",
                           "costs": a.bills_moved[plans].tail(12).sum().round(0).to_dict()})
    tracked = [{"month": str(mo), "label": f"{mo.start_time:%B %Y}", "tick": f"{mo.start_time:%b}",
                "actual": None if pd.isna(r.actual) else round(r.actual, 0),
                "so_far": round(month_to_date, 0) if mo == current else None,
                "predicted": round(r.predicted, 0), "miss": None if pd.isna(r.miss) else round(r.miss, 1)}
               for mo, r in tracking.iterrows()]
    bill_months = sorted(set(actual.index[-12:]) | set(predicted.index))
    chart_bills = [{"month": str(mo), "label": f"{mo.start_time:%B %Y}", "tick": f"{mo.start_time:%b}",
                    "actual": {p: None if mo not in actual.index else round(float(actual.loc[mo, p]), 0) for p in plans},
                    "predicted": {p: None if mo not in predicted.index else round(float(predicted.loc[mo, p]), 0)
                                  for p in plans}} for mo in bill_months]
    table_changes = [{"from": f"{r['from']:%b %d, %Y}", "to": f"{r['to']:%b %d, %Y}", "days": int(r.days),
                      "kw": round(r.kw, 2), "kwh": round(r.kwh, 0), "cause": "unknown: worth checking"}
                     for _, r in changes.iterrows()]

    tiles = []
    if len(monthly):
        tiles.append({"label": f"{monthly.index[-1]:%B} use", "value": f"{monthly.kwh.iloc[-1]:,.0f} kWh", "note": last_note})
    if now_bills is not None:
        tiles.append({"label": f"{current.start_time:%B} forecast", "value": f"{predicted.loc[current, 'kwh']:,.0f} kWh",
                      "note": f"${now_bills.iloc[0]:,.0f} ({now_bills.index[0]}) to ${now_bills.iloc[-1]:,.0f} ({now_bills.index[-1]})"})
    tiles.append({"label": "Forecast accuracy", "value": f"±{mean_miss:.0f}%" if mean_miss is not None else "–",
                  "note": f"average miss over {len(done)} months tracked" if len(done) else "after the first full month"})
    if len(a.on_peak):
        tiles.append({"label": "Share of use 1-9 pm", "value": f"{a.on_peak.share.iloc[-1]:.0f}%",
                      "note": f"in {a.on_peak.index[-1]:%B}; NiteFlex's on-peak hours"})
    if len(last12) >= 12:
        tiles.append({"label": "Likely cheapest plan", "value": best, "note": "on your last 12 months"})

    model_note = ("the forecaster trained on your data" if method == "model"
                  else "a temperature model (the forecaster needs about 8 months of history)")
    return {
        "asof": f"Meter data through {last_day:%B %-d, %Y}. Estimates come from your meter and local weather.",
        "tiles": tiles, "signals": signals, "monthly": chart_monthly, "daily": chart_daily,
        "daily_note": f"Forecast from {ahead.index[0]:%b %-d} by {model_note}, with normal temperatures for each date.",
        "shape": a.shape, "plans": {"groups": groups, "note": "What each plan would cost for the same use. "
                                                              "Before taxes and the fuel adjustment (PCA)."},
        "anomalies": table_changes, "tracked": tracked,
        "tracked_note": "Each prediction was made from the data before its month, and kept."
                        + (f" Average miss so far: {mean_miss:.0f}%." if mean_miss is not None else ""),
        "bills": chart_bills, "plan_names": plans, "default_plan": best,
        "footer": "Breakdowns are statistical estimates (cooling and heating from temperature, high-power loads "
                  "from short spikes), so read them as 'about' and 'likely'. Rates: Cobb EMC 2026 schedules.",
    }


def write(data, path):
    page = resources.files("homeenergy").joinpath("templates/dashboard.html").read_text()
    payload = json.dumps(data, default=float).replace("</", "<\\/")      # safe inside a <script> tag
    path.write_text(page.replace("/*DATA*/null", payload))
