# --------------------------------------------------
# 30-day forecast: Hybrid 1D-CNN -> Transformer, trained on each user's own data
# --------------------------------------------------
# One model per month, trained only on data before the 1st of that month. Its prediction for the month
# is logged once and kept, so the dashboard can show honest predicted-vs-actual months. The same model
# also gives the rolling 30-day forecast from the latest day. Future temperature: the normal for the date.
# With less than min_days of history, a degree-day line stands in for the model.

import random
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.lib.stride_tricks import sliding_window_view
from torch.utils.data import DataLoader, TensorDataset

from .analysis import degree_days, fit_degree_days
from .config import CONFIG

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------- normal temperature and the daily series ----------

def normal_temps(hourly):
    """Average °F for each day of the year and hour, smoothed over +/- normal_window_days."""
    w = CONFIG["forecast"]["normal_window_days"]
    t = hourly.temp_f
    by_day_hour = t.groupby([t.index.dayofyear, t.index.hour]).mean().unstack().reindex(range(1, 367))
    by_day_hour = by_day_hour.interpolate(limit_direction="both")
    wrapped = pd.concat([by_day_hour.iloc[-w:], by_day_hour, by_day_hour.iloc[:w]])     # Dec 31 next to Jan 1
    return wrapped.rolling(2 * w + 1, center=True).mean().iloc[w:-w].to_numpy()          # (366, 24)


def daily_series(hourly):
    """Complete days only: kwh, temp_f, normal_f."""
    normal = normal_temps(hourly)
    h = hourly.assign(normal_f=normal[hourly.index.dayofyear - 1, hourly.index.hour])
    d = h.resample("D").agg({"kwh": "sum", "temp_f": "mean", "normal_f": "mean"})
    return d[h.kwh.resample("D").count() == 24], normal


def pad_future(daily, start, H, normal):
    """The days before start, plus H days from start at normal temperature (kWh placeholder 0)."""
    past = daily[daily.index < start]
    future = pd.date_range(start, periods=H, freq="D")
    nf = normal[future.dayofyear - 1].mean(axis=1)
    pad = pd.DataFrame({"kwh": 0.0, "temp_f": nf, "normal_f": nf}, index=future)
    return pd.concat([past, pad]).asfreq("D").interpolate(limit_direction="both")


# ---------- examples ----------

def make_examples(series, cutoff, stats=None):
    """
    Sliding windows over series (kwh, temp_f, normal_f by day). Examples whose forecast ends before
    cutoff - val_days train, those ending in the last val_days before cutoff validate, and the one that
    starts at cutoff is the forecast. stats: normalization from training (computed when None).
    """
    cfg = CONFIG["forecast"]
    W, H, ref = cfg["window"], cfg["horizon"], cfg["model"]["level_steps"]
    t = series.index
    kwh, temp, normal = (series[c].to_numpy(dtype="float64") for c in ("kwh", "temp_f", "normal_f"))
    n = len(series) - W - H + 1
    first, last = t[W:W + n], t[W + H - 1:W + H - 1 + n]
    val_start = cutoff - pd.Timedelta(days=cfg["val_days"])
    split = {"train": np.where(last < val_start)[0],
             "val": np.where((last >= val_start) & (last < cutoff))[0],
             "now": np.where(first == cutoff)[0]}
    if stats is None:
        known = t < val_start
        stats = {"mu_k": float(kwh[known].mean()), "sd_k": float(kwh[known].std()),
                 "mu_t": float(temp[known].mean()), "sd_t": float(temp[known].std())}
    k_std = (kwh - stats["mu_k"]) / stats["sd_k"]
    t_std, n_std = (temp - stats["mu_t"]) / stats["sd_t"], (normal - stats["mu_t"]) / stats["sd_t"]

    a, b = 2 * np.pi * t.dayofweek / 7, 2 * np.pi * t.dayofyear / 365.25
    cal = np.stack([np.sin(a), np.cos(a), np.sin(b), np.cos(b)])
    past = np.vstack([k_std, t_std, cal]).astype(np.float32)
    recent_temp = sliding_window_view(t_std, W)[:n, -ref:].mean(1, keepdims=True)
    future_temp = sliding_window_view(n_std[W:], H)[:n] - recent_temp          # vs the recent average
    cal_ahead = sliding_window_view(cal[:, W:], H, axis=1)[:, :n].transpose(1, 0, 2)
    return SimpleNamespace(
        n=n, H=H, first=first, split=split, stats=stats,
        X_past=sliding_window_view(past, W, axis=1)[:, :n].transpose(1, 0, 2).copy(),        # (n, 6, W)
        X_future=np.concatenate([future_temp[:, None], cal_ahead], 1).astype(np.float32),    # (n, 5, H)
        Y=sliding_window_view(k_std.astype(np.float32), H)[W:W + n].copy(),                  # (n, H)
        actual=sliding_window_view(kwh, H)[W:W + n],
    )


def loader(ex, idx, shuffle, batch_size, seed=0):
    ds = TensorDataset(*(torch.from_numpy(np.ascontiguousarray(a[idx])) for a in (ex.X_past, ex.X_future, ex.Y)))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=torch.Generator().manual_seed(seed))


# ---------- model ----------

class HybridForecaster(nn.Module):
    # CNN: local patterns, then patches -> tokens. Transformer: self-attention across the whole input.
    # The [CLS] output plus the known future inputs (temperature, calendar) feed a head for every step.
    # The forecast is the recent average plus the predicted shape (so a lasting change carries over),
    # and each step can follow the latest value (learned weight per step).
    def __init__(self, n_past, n_future, seq_len, horizon, d_model, kernel, patch, heads, layers,
                 dropout, head_hidden, level_steps):
        super().__init__()
        self.level_steps = level_steps
        self.cnn = nn.Sequential(
            nn.Conv1d(n_past, d_model, kernel, padding=kernel // 2), nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel, padding=kernel // 2), nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=patch, stride=patch),
        )
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.randn(1, seq_len // patch + 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model + n_future * horizon, head_hidden), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(head_hidden, horizon))
        self.last_gain = nn.Parameter(torch.zeros(horizon))

    def forward(self, x, future):
        level = x[:, 0, -self.level_steps:].mean(1, keepdim=True)
        last = x[:, 0, -1:] - level
        x = torch.cat([x[:, :1] - level.unsqueeze(2), x[:, 1:]], 1)
        tokens = self.cnn(x).transpose(1, 2)
        h = self.encoder(torch.cat([self.cls.expand(len(x), -1, -1), tokens], 1) + self.pos)
        return level + self.head(torch.cat([self.norm(h[:, 0]), future.flatten(1)], 1)) + self.last_gain * last


def build_model(ex):
    cfg = CONFIG["forecast"]
    return HybridForecaster(ex.X_past.shape[1], ex.X_future.shape[1], cfg["window"], cfg["horizon"], **cfg["model"])


@torch.no_grad()
def predict(model, ex, idx):
    model.eval()
    out = [model(x.to(DEVICE), f.to(DEVICE)).cpu() for x, f, _ in loader(ex, idx, False, 512)]
    return torch.cat(out).numpy() * ex.stats["sd_k"] + ex.stats["mu_k"]


def train(ex, seed):
    tc = CONFIG["forecast"]["train"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = build_model(ex).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"])
    data = loader(ex, ex.split["train"], True, tc["batch_size"], seed)
    best, best_state, wait = np.inf, None, 0
    for _ in range(tc["epochs"]):
        model.train()
        for x, f, y in data:
            loss = F.l1_loss(model(x.to(DEVICE), f.to(DEVICE)), y.to(DEVICE))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        val = float(np.abs(predict(model, ex, ex.split["val"]) - ex.actual[ex.split["val"]]).mean())
        if val < best:
            best, wait, best_state = val, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= tc["patience"]:
                break
    model.load_state_dict(best_state)
    return model


def models_for(month, daily, normal, models_dir, seeds, log):
    """The models trained on data before the 1st of month (trained now if not saved yet)."""
    cutoff = month.start_time
    ex = make_examples(pad_future(daily, cutoff, CONFIG["forecast"]["horizon"], normal), cutoff)
    models = []
    for seed in seeds:
        path = models_dir / f"daily-{month}-s{seed}.pt"
        if path.exists():
            saved = torch.load(path, map_location="cpu")
            model = build_model(ex)
            model.load_state_dict(saved["state"])
            stats = saved["stats"]
        else:
            log(f"  training the forecaster for {month} (seed {seed})...")
            model, stats = train(ex, seed), ex.stats
            torch.save({"state": model.state_dict(), "stats": stats}, path)
        models.append((model.to(DEVICE), stats))
    return models


def forecast_from(daily, start, models, normal):
    """30 daily kWh from start, the average of the models."""
    H = CONFIG["forecast"]["horizon"]
    series = pad_future(daily, start, H, normal)
    runs = []
    for model, stats in models:
        ex = make_examples(series, start, stats)
        runs.append(predict(model, ex, ex.split["now"])[0])
    days = pd.date_range(start, periods=H, freq="D")
    return pd.DataFrame({"forecast_kwh": np.mean(runs, axis=0),
                         "normal_temp_f": normal[days.dayofyear - 1].mean(axis=1)}, index=days)


def degree_day_forecast(daily, start, normal):
    """Fallback for short histories: the degree-day line, scaled to the last 28 days."""
    balance = CONFIG["analysis"]["balance_f"]
    past = daily[daily.index < start]
    cdd, hdd = degree_days(past.temp_f, balance)
    c = fit_degree_days(past.kwh, cdd, hdd, np.ones(len(past), bool))
    line = lambda t: c[0] + c[1] * np.clip(t - balance, 0, None) + c[2] * np.clip(balance - t, 0, None)
    recent = past.tail(28)
    scale = recent.kwh.mean() / max(line(recent.temp_f).mean(), 1e-6)
    days = pd.date_range(start, periods=CONFIG["forecast"]["horizon"], freq="D")
    nf = normal[days.dayofyear - 1].mean(axis=1)
    return pd.DataFrame({"forecast_kwh": scale * line(nf), "normal_temp_f": nf}, index=days)


def update(hourly, db, models_dir, log=print):
    """
    Log a prediction for the current month (and backfill_months before it, first time only), keep only the
    current month's models, and return (forecast for the next 30 days, the full log, method name).
    """
    cfg = CONFIG["forecast"]
    models_dir.mkdir(exist_ok=True)
    daily, normal = daily_series(hourly)
    nxt = daily.index[-1] + pd.Timedelta(days=1)
    current = pd.Period(nxt, "M")
    logged = set(db.execute("SELECT DISTINCT month FROM forecast_log").df().month)
    enough = lambda month: (month.start_time - daily.index[0]).days >= cfg["min_days"]

    # From the month after the last logged one (so a month the app wasn't run in still gets logged,
    # from data before it); the first time, backfill_months before the current one
    first = max(pd.Period(m, "M") for m in logged) + 1 if logged else current - cfg["backfill_months"]
    months = pd.period_range(min(first, current), current, freq="M")
    for month in months:
        if str(month) in logged or month.start_time < daily.index[0] + pd.Timedelta(days=cfg["window"]):
            continue
        start = month.start_time
        if enough(month):
            seeds = cfg["train"]["seeds"] if month == current else cfg["train"]["seeds"][:1]
            fc = forecast_from(daily, start, models_for(month, daily, normal, models_dir, seeds, log), normal)
        else:
            fc = degree_day_forecast(daily, start, normal)
        days = pd.date_range(start, month.end_time.normalize(), freq="D")
        db.register("new_rows", pd.DataFrame({
            "month": str(month), "date": days, "forecast_kwh": fc.forecast_kwh.reindex(days).ffill().round(2),
            "data_through": start - pd.Timedelta(days=1), "logged_on": pd.Timestamp.today().normalize()}))
        db.execute("INSERT OR REPLACE INTO forecast_log SELECT * FROM new_rows")
        db.unregister("new_rows")
        log(f"  logged the {month} prediction")

    if enough(current):
        ahead = forecast_from(daily, nxt, models_for(current, daily, normal, models_dir,
                                                     cfg["train"]["seeds"], log), normal)
        method = "model"
    else:
        ahead, method = degree_day_forecast(daily, nxt, normal), "degree-day"
    for old in models_dir.glob("daily-*.pt"):                 # keep only this month's models
        if not old.name.startswith(f"daily-{current}-"):
            old.unlink()
    log_df = db.execute("SELECT * FROM forecast_log ORDER BY date").df()
    return ahead, log_df, method
