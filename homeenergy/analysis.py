# --------------------------------------------------
# Analysis: spikes, lasting changes, daily breakdown, daily shape, on-peak use, plan costs
# --------------------------------------------------
# Generalized from the course notebooks (anomalies, patterns, rate-plans). Nothing here is tuned to one
# household: normal behavior is learned from the first year of each user's own data.

from types import SimpleNamespace

import numpy as np
import pandas as pd

from .bills import PLANS, all_bills, monthly_summary
from .config import CONFIG


def degree_days(temp_f, balance):
    return (temp_f - balance).clip(lower=0), (balance - temp_f).clip(lower=0)      # cooling, heating


def fit_degree_days(y, cdd, hdd, ref):
    """Least-squares y = a + b x cooling degrees + c x heating degrees on the reference days."""
    X = np.c_[np.ones(ref.sum()), cdd[ref], hdd[ref]]
    coef, *_ = np.linalg.lstsq(X, y[ref], rcond=None)
    return coef


def find_spikes(hourly, cfg):
    """Hours far above that hour's recent normal (e.g. EV charging), grouped into sessions."""
    normal = hourly.kwh.groupby(hourly.index.hour).transform(
        lambda s: s.rolling(cfg["baseline_days"], min_periods=cfg["min_days"]).median().shift(1))
    above = hourly.kwh - normal
    spike = above >= cfg["threshold_kwh"]
    sid = (spike & ~spike.shift(1, fill_value=False)).cumsum().where(spike)
    g = above[spike].groupby(sid[spike])
    sessions = pd.DataFrame({"start": g.apply(lambda s: s.index[0]), "hours": g.size(),
                             "kwh": g.sum()}).reset_index(drop=True)
    return above.where(spike, 0.0), sessions


def cusum_changes(x, sigma, k, h):
    """CUSUM with a moving reference: each alarm starts a new level."""
    level, up, down = 0.0, 0.0, 0.0
    up_start = down_start = x.index[0]
    alarms = []
    for day, value in x.items():
        z = (value - level) / sigma
        if up == 0:
            up_start = day
        if down == 0:
            down_start = day
        up, down = max(0.0, up + z - k), max(0.0, down - z - k)
        if up > h or down > h:
            start = up_start if up > h else down_start
            new_level = x[start:day].mean()
            alarms.append({"start": start, "detected": day})
            level, up, down = new_level, 0.0, 0.0
    return pd.DataFrame(alarms, columns=["start", "detected"])


def move_to_midnight(hourly, excess, sessions):
    """Meter kWh with every spike session that started outside midnight-6 am moved to the next midnight."""
    kwh = hourly.kwh - excess
    moved = excess.copy() * 0
    for _, s in sessions.iterrows():
        part = excess[s.start:s.start + pd.Timedelta(hours=int(s.hours) - 1)]
        if s.start.hour in PLANS["NiteFlex"]["super_hours"]:
            shift = pd.Timedelta(0)
        else:
            shift = s.start.normalize() + pd.Timedelta(days=1) - s.start
        part.index = part.index + shift
        moved = moved.add(part, fill_value=0)
    return (kwh + moved.reindex(kwh.index).fillna(0)).rename("kwh")


def analyze(hourly):
    cfg = CONFIG["analysis"]
    balance, sh = cfg["balance_f"], cfg["shifts"]

    # Days, and the reference period (the first year) that defines normal
    days = pd.DataFrame({
        "kwh": hourly.kwh.resample("D").sum(),
        "baseload": hourly.kwh.resample("D").apply(lambda s: s.nsmallest(sh["lowest_hours"]).mean()),
        "temp_f": hourly.temp_f.resample("D").mean(),
    })
    days["cdd"], days["hdd"] = degree_days(days.temp_f, balance)
    ref = (days.index < days.index[0] + pd.Timedelta(days=cfg["reference_days"])).astype(bool)

    # Spikes
    excess, sessions = find_spikes(hourly, cfg["spikes"])

    # Lasting changes in temperature-adjusted baseload
    b = fit_degree_days(days.baseload, days.cdd, days.hdd, ref)
    diff = days.baseload - (b[0] + b[1] * days.cdd + b[2] * days.hdd)              # kWh per hour = kW
    sigma = diff[ref].std()
    alarms = cusum_changes(diff, sigma, sh["k"], sh["h"])
    edges = [days.index[0], *alarms.start, days.index[-1] + pd.Timedelta(days=1)]
    segments = pd.DataFrame([{"from": s, "to": e - pd.Timedelta(days=1), "days": (e - s).days,
                              "kw": diff[s:e - pd.Timedelta(days=1)].mean()}
                             for s, e in zip(edges[:-1], edges[1:])])
    segments["lasting"] = segments.kw.abs() >= sh["flag_kw"]
    changes = segments[segments.lasting].copy()
    changes["kwh"] = changes.kw * 24 * changes.days

    # Each day split into parts
    u = fit_degree_days(days.kwh, days.cdd, days.hdd, ref)
    level = pd.Series(0.0, index=days.index)
    for _, s in changes.iterrows():
        level[s["from"]:s["to"]] = s.kw
    breakdown = pd.DataFrame({
        "kwh": days.kwh, "base": u[0], "cooling": u[1] * days.cdd, "heating": u[2] * days.hdd,
        "EV-like spikes": excess.resample("D").sum(), "lasting change": level * 24,
    })
    breakdown["other"] = breakdown.kwh - breakdown.drop(columns="kwh").sum(axis=1)
    breakdown["temp_f"] = days.temp_f

    # Typical weekday by season, spikes removed
    house = hourly.kwh - excess
    season_of = {m: s for s, months in cfg["seasons"].items() for m in months}
    weekday = house[hourly.index.weekday < 5]
    shape = {s: g.groupby(g.index.hour).mean().reindex(range(24)).round(2).tolist()
             for s, g in weekday.groupby(weekday.index.month.map(season_of))}

    # On-peak (1-9 pm) share by month, and its cooling part
    on_hours = CONFIG["dashboard"]["on_peak_hours"]
    d = pd.DataFrame({"house": house.resample("D").sum(),
                      "on_peak": house[hourly.index.hour.isin(on_hours)].resample("D").sum(),
                      "cdd": days.cdd, "hdd": days.hdd})
    p = fit_degree_days(d.on_peak, d.cdd, d.hdd, ref)
    d["on_peak_cooling"] = p[1] * d.cdd
    full = d.house.resample("MS").count() >= 28
    on_peak = d.resample("MS").mean()[full]
    on_peak["share"] = 100 * on_peak.on_peak / on_peak.house

    # Bills for every complete month, as used and with spike sessions moved to midnight
    first_day, last_day = hourly.index.min().normalize(), hourly.index.max().normalize()
    summary = monthly_summary(hourly.kwh.rename("kwh").reset_index())
    complete = [m for m in summary.index if m.start_time >= first_day and m.end_time.normalize() <= last_day]
    bills = all_bills(summary).loc[complete]
    moved = move_to_midnight(hourly, excess, sessions).reset_index()
    bills_moved = all_bills(monthly_summary(moved)).loc[complete]

    return SimpleNamespace(days=days, breakdown=breakdown, sessions=sessions, excess=excess,
                           segments=segments, changes=changes, shape=shape, on_peak=on_peak,
                           bills=bills, bills_moved=bills_moved, complete=complete,
                           temp_coef=u, reference_end=days.index[ref][-1])
