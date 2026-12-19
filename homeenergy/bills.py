# --------------------------------------------------
# Cobb EMC residential rate plans (2026 schedules) and monthly bills
# --------------------------------------------------
# Used by analysis.py (bills from past use) and dashboard.py (bills from actual and predicted
# use), so every part of the app prices a month the same way. PCA and taxes are not included.

import pandas as pd

PLANS = {
    "Fixed": {                               # schedule FIXED
        "service": 40.00,                    # $ per month
        "per_kwh": 0.0825,
    },
    "Standard": {                            # schedule R-12
        "service": 33.00,
        "tier_kwh": 1000,                    # first 1000 kWh each month
        "first": 0.083,
        "over_winter": 0.090,                # above 1000 kWh, Nov-Apr
        "over_summer": 0.125,                # above 1000 kWh, May-Oct
        "summer_months": [5, 6, 7, 8, 9, 10],
    },
    "NiteFlex": {                            # time of use, every day of the week
        "service": 33.00,
        "on_peak": 0.14,                     # 1 pm - 9 pm
        "off_peak": 0.075,                   # 6 am - 1 pm and 9 pm - midnight
        "super_off": 0.05,                   # midnight - 6 am, after the free kWh
        "super_free_kwh": 400,               # first 400 super-off-peak kWh each month are free
        "on_hours": range(13, 21),           # hour-starting 13..20
        "super_hours": range(0, 6),          # hour-starting 0..5
    },
    "SmartChoice": {                         # schedule R-14
        "service": 33.00,
        "per_kwh": 0.075,
        "peak_free": 3,                      # first 3 kWh in the peak hour are free
        "peak_rate": 5.95,                   # $ per kWh above that, every month
        "ratchet_months": 12,                # the peak stays on the bill for 12 months
        # Peak periods are announced weekdays, Jun-Sep, 2-7 pm. The actual days aren't in the
        # data, so every such weekday counts: the result is an upper bound for this plan.
        "peak_months": [6, 7, 8, 9],
        "peak_hours": range(14, 19),         # hour-starting 14..18
    },
}


def niteflex_period(hours, plans=PLANS):
    nf = plans["NiteFlex"]
    hours = pd.Series(hours)
    period = pd.Series("off_peak", index=hours.index)
    period[hours.isin(nf["on_hours"])] = "on_peak"
    period[hours.isin(nf["super_hours"])] = "super_off"
    return period.values


def monthly_summary(h, plans=PLANS):
    """One row per month of what the plans bill on. h: columns ts, kwh (hourly)."""
    sc = plans["SmartChoice"]
    ts, hour = h.ts, h.ts.dt.hour
    month = ts.dt.to_period("M")
    period = niteflex_period(hour, plans)
    in_peak_window = (ts.dt.weekday < 5) & ts.dt.month.isin(sc["peak_months"]) & hour.isin(sc["peak_hours"])

    m = h.groupby(month).agg(kwh=("kwh", "sum"), max_hour=("kwh", "max"))
    m = m.join(h.groupby([month, period]).kwh.sum().unstack())
    m["peak_window_max"] = h[in_peak_window].groupby(month[in_peak_window]).kwh.max()
    m.index.name = "month"
    return m


def bill_fixed(m, r):
    return r["service"] + r["per_kwh"] * m.kwh


def bill_standard(m, r):
    over_rate = m.index.month.isin(r["summer_months"])
    over_rate = pd.Series(over_rate, index=m.index).map({True: r["over_summer"], False: r["over_winter"]})
    first_kwh = m.kwh.clip(upper=r["tier_kwh"])
    return r["service"] + r["first"] * first_kwh + over_rate * (m.kwh - first_kwh)


def bill_niteflex(m, r):
    super_billed = (m.super_off - r["super_free_kwh"]).clip(lower=0)
    return r["service"] + r["on_peak"] * m.on_peak + r["off_peak"] * m.off_peak + r["super_off"] * super_billed


def bill_smartchoice(m, r):
    # Billed peak = highest peak-window hour in this and the previous 11 months.
    # Before any peak window has occurred, the month's highest hour is used (per the schedule).
    ratchet = m.peak_window_max.rolling(r["ratchet_months"], min_periods=1).max()
    peak = ratchet.fillna(m.max_hour)
    return r["service"] + r["per_kwh"] * m.kwh + r["peak_rate"] * (peak - r["peak_free"]).clip(lower=0)


BILLS = {"Fixed": bill_fixed, "Standard": bill_standard, "NiteFlex": bill_niteflex, "SmartChoice": bill_smartchoice}


def all_bills(m, plans=PLANS):
    """Monthly bill for each plan, from a monthly_summary table."""
    b = pd.DataFrame({name: f(m, plans[name]) for name, f in BILLS.items()})
    b.insert(0, "kwh", m.kwh)
    return b
