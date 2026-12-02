"""Feature engineering for direct multi-horizon (1..24h ahead) forecasting.

For a forecast made at origin T (data known up to T-1h) for target hour t = T+h-1,
every feature is built from values at or before T-1h. Features are computed on a
wide (time x machine) frame and aligned on the *target* time by shifting by h,
so the same function serves training, backtesting and production (no leakage).
"""
import numpy as np
import pandas as pd

HORIZON = 24
FEATURES = ["h", "last", "mean_6h", "mean_24h", "std_24h", "max_24h", "mean_168h",
            "lag_24", "lag_168", "delta_24_168", "hour_sin", "hour_cos", "dow", "machine_mean"]


def wide(hourly: pd.DataFrame) -> pd.DataFrame:
    w = hourly.pivot(index="ts", columns="machine_id", values="y")
    full = pd.date_range(w.index.min(), w.index.max(), freq="1h")
    return w.reindex(full)


def build(W: pd.DataFrame, machine_mean: pd.Series, horizons=range(1, HORIZON + 1)) -> pd.DataFrame:
    """Long frame with one row per (machine, target ts, horizon h)."""
    roll = {k: W.rolling(n, min_periods=max(n // 2, 1)) for k, n in (("6", 6), ("24", 24), ("168", 168))}
    base = {
        "last": W, "mean_6h": roll["6"].mean(), "mean_24h": roll["24"].mean(),
        "std_24h": roll["24"].std(), "max_24h": roll["24"].max(), "mean_168h": roll["168"].mean(),
    }
    lag24, lag168 = W.shift(24), W.shift(168)
    out = []
    for h in horizons:
        cols = {k: v.shift(h) for k, v in base.items()}  # known at origin T-1 = t-h
        cols["lag_24"], cols["lag_168"] = lag24, lag168  # t-24 <= T-1 since h <= 24
        cols["y"] = W
        df = pd.concat({k: v.stack(future_stack=True) for k, v in cols.items()}, axis=1)
        df.index.names = ["ts", "machine_id"]
        df = df.reset_index()
        df["h"] = h
        out.append(df)
    df = pd.concat(out, ignore_index=True)
    df["delta_24_168"] = df["mean_24h"] - df["mean_168h"]   # recent trend / regime change
    hour = df["ts"].dt.hour
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    df["dow"] = df["ts"].dt.dayofweek
    df["machine_mean"] = df["machine_id"].map(machine_mean)
    return df.dropna(subset=["last", "lag_24"])


def future_frame(W: pd.DataFrame, hours: int = HORIZON) -> pd.DataFrame:
    fut = pd.date_range(W.index.max() + pd.Timedelta(hours=1), periods=hours, freq="1h")
    return pd.concat([W, pd.DataFrame(index=fut, columns=W.columns, dtype=float)])
