"""Next-day 12:00 PM2.5 forecast for the 468 Bihar stations.

Kernel ridge regression selected in main.ipynb: standardised features plus 800 RBF
(Nystroem) features, ridge-fitted on the change y(t+24h) - y(t); the value at issue time is added back.
Fitted in Part 5 on all targets up to 30 Nov 2024. model.pkl holds plain numpy arrays (scaler, Nystroem
landmarks and normalisation, ridge coefficients), so only numpy/pandas/joblib are needed here.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODEL = joblib.load(HERE / "model.pkl")
STATIONS = pd.read_csv(HERE / "bihar_stations.csv", dtype={"sensor_id": str}).set_index("sensor_id")
IDS = list(STATIONS.index)
N = len(IDS)
T0 = pd.Timestamp("2024-01-01")

_x = (STATIONS.longitude.to_numpy() - 85.5) * 100.3
_y = (STATIONS.latitude.to_numpy() - 25.7) * 110.6
_D = np.hypot(_x[:, None] - _x[None, :], _y[:, None] - _y[None, :])
np.fill_diagonal(_D, np.inf)


def _radius_weights(r):
    M = (_D < r).astype(float)
    empty = M.sum(1) == 0
    M[empty, np.argmin(_D[empty], 1)] = 1
    return M / M.sum(1, keepdims=True)


RADII = [_radius_weights(r) for r in (15, 30, 60)]


def features(h, t, st_mean):
    """Hourly values ending at t; rolling means use available history up to 720 rows."""
    lag = h[-1]; w24 = h[-24:]; m24 = w24.mean(0)
    full = lambda v: np.full(N, v)
    recent = [h[-k - 1] for k in range(6)] + [m24, w24.max(0), w24.min(0), w24.std(0)]
    trend = [lag - h[-25], m24 - h[-48:-24].mean(0), lag - h[-4]]
    neighbour = [M @ x for M in RADII for x in (lag, m24, h[-25])]
    network = [full(lag.mean()), full(m24.mean()), full(h[-25].mean()), full(h[-168:].mean()), full(lag.std())]
    m30 = h[-720:].mean(0)
    station = [m30, m30 - m30.mean(), st_mean]
    d = (t.normalize() - T0).days
    calendar = [full(np.sin(2 * np.pi * d / 365)), full(np.cos(2 * np.pi * d / 365)),
                full(np.sin(2 * np.pi * t.day_of_week / 7)), full(np.cos(2 * np.pi * t.day_of_week / 7))]
    groups = dict(recent=recent, trend=trend, neighbour=neighbour,
                  network=network, station=station, calendar=calendar)
    return np.column_stack([v for group in MODEL["groups"] for v in groups[group]])


def forecast(history: pd.DataFrame, issue_time: pd.Timestamp) -> pd.Series:
    """history: wide hourly table (DatetimeIndex 'timestamp', one string column per sensor_id),
    every hour from 1 Jan 2024 00:00 up to and including issue_time.
    issue_time: 12:00 on some day (IST).
    Returns predicted PM2.5 for issue_time + 24 h, indexed by sensor_id (all 468 stations)."""
    hist = history.loc[:issue_time].copy()
    hist.columns = hist.columns.astype(str)
    h = hist[IDS].iloc[-720:].to_numpy(dtype=float)
    h = pd.DataFrame(h).ffill().bfill().to_numpy()          # guard against any missing values

    X = features(h, issue_time, MODEL["st_mean"])
    Z = (X - MODEL["mean"]) / MODEL["scale"]
    C = MODEL["components"]
    sq = (Z ** 2).sum(1)[:, None] + (C ** 2).sum(1)[None, :] - 2 * Z @ C.T
    K = np.exp(-MODEL["gamma"] * np.maximum(sq, 0))           # RBF kernel to the Nystroem landmarks
    F = np.hstack([Z, K @ MODEL["normalization"].T])
    pred = F @ MODEL["coef"] + MODEL["intercept"] + h[-1]      # model predicts the change from now

    bad = ~np.isfinite(pred)
    pred[bad] = h[-1][bad]                                  # fall back to persistence
    pred = np.nan_to_num(pred, nan=np.nanmean(h[-1]))
    return pd.Series(np.clip(pred, 0, None), index=IDS, name="pm25_forecast")
