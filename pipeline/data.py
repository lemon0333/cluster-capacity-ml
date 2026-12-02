"""Load the aggregated Google trace into tidy machine-level time series."""
import glob
import os

import pandas as pd

from .config import DATA_DIR, TRACE_EPOCH


def load_machine_capacity() -> pd.DataFrame:
    me = pd.read_parquet(os.path.join(DATA_DIR, "raw", "machine_events.parquet"))
    me = me[me["event"] == 0].dropna(subset=["cpu_cap", "mem_cap"])  # ADD events
    return (me.sort_values("time_us").groupby("machine_id", as_index=False).last()
              [["machine_id", "cpu_cap", "mem_cap", "platform"]])


def load_raw_usage() -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(DATA_DIR, "raw", "task_usage_agg", "*.parquet")))
    df = pd.concat(pd.read_parquet(f) for f in files)
    # a 5-min window can straddle two part files -> re-aggregate
    return df.groupby(["machine_id", "window"], as_index=False).sum()


def build_metrics(min_coverage: float = 0.9) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (metrics, machines). metrics: machine_id, ts, cpu_util, mem_util, mem_alloc, tasks."""
    usage, cap = load_raw_usage(), load_machine_capacity()
    df = usage.merge(cap, on="machine_id", how="inner")
    df["ts"] = pd.Timestamp(TRACE_EPOCH) + pd.to_timedelta(df["window"] * 300, unit="s")
    df["cpu_util"] = df["cpu"] / df["cpu_cap"]
    df["mem_util"] = df["mem"] / df["mem_cap"]
    df["mem_alloc"] = df["mem_assigned"] / df["mem_cap"]
    # keep machines that were present for most of the trace (drop short-lived ones)
    n_windows = df["window"].max() - df["window"].min() + 1
    cov = df.groupby("machine_id")["window"].nunique() / n_windows
    keep = cov[cov >= min_coverage].index
    df = df[df["machine_id"].isin(keep)]
    cols = ["machine_id", "ts", "cpu_util", "mem_util", "mem_alloc", "tasks"]
    return df[cols].sort_values(["machine_id", "ts"]).reset_index(drop=True), cap[cap.machine_id.isin(keep)]


def to_hourly(metrics: pd.DataFrame, value: str = "cpu_util") -> pd.DataFrame:
    """Hourly mean per machine on a complete grid (gaps forward-filled, max 3h)."""
    out = []
    for mid, g in metrics.groupby("machine_id"):
        s = g.set_index("ts")[value].resample("1h").mean()
        s = s.ffill(limit=3)
        out.append(pd.DataFrame({"machine_id": mid, "ts": s.index, "y": s.values}))
    return pd.concat(out, ignore_index=True).dropna()
