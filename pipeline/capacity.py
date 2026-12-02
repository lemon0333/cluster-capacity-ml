"""Capacity sizing: project p95 CPU forward and turn it into a recommendation."""
import numpy as np
import pandas as pd
from scipy.stats import theilslopes

from .config import CAPACITY_HORIZON_D, CPU_THRESHOLD, RIGHTSIZE_P95


def daily_p95(df: pd.DataFrame, col: str = "y") -> pd.DataFrame:
    return (df.set_index("ts").groupby("machine_id")[col].resample("1D").quantile(0.95)
              .rename("p95").reset_index())


def advise(hourly: pd.DataFrame, long_fc: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    """hourly: history (machine_id, ts, y=cpu_util); long_fc: Prophet hourly forecast for horizon."""
    hist = daily_p95(hourly)
    # two risk tiers: the point forecast crossing -> scale_up;
    # only the upper bound of the 80% interval crossing -> watch
    fut = daily_p95(long_fc.rename(columns={"yhat": "y"}))
    fut_hi = daily_p95(long_fc.rename(columns={"yhat_upper": "y"}))
    mem = metrics.groupby("machine_id")[["mem_alloc", "mem_util"]].mean()
    rows = []
    for mid, h in hist.groupby("machine_id"):
        h = h.dropna()
        now = float(h["p95"].tail(7).mean())
        slope = float(theilslopes(h["p95"].to_numpy(), np.arange(len(h)))[0]) if len(h) > 3 else 0.0
        f = fut[fut["machine_id"] == mid].reset_index(drop=True)
        fh = fut_hi[fut_hi["machine_id"] == mid].reset_index(drop=True)
        first = lambda d: float(d.index[d["p95"] >= CPU_THRESHOLD][0] + 1) if (d["p95"] >= CPU_THRESHOLD).any() else np.nan
        days = 0.0 if now >= CPU_THRESHOLD else first(f)
        days_hi = first(fh)
        fc_p95 = float(f["p95"].tail(7).mean()) if len(f) else now
        ratio = float(mem.loc[mid, "mem_alloc"] / max(mem.loc[mid, "mem_util"], 1e-6)) if mid in mem.index else np.nan
        if not np.isnan(days) and days <= CAPACITY_HORIZON_D:
            rec = "scale_up"
            reason = (f"p95 CPU already above {CPU_THRESHOLD:.0%}" if days == 0 else
                      f"p95 CPU forecast to cross {CPU_THRESHOLD:.0%} in {days:.0f} day(s)")
        elif not np.isnan(days_hi):
            rec = "watch"
            reason = f"upper forecast bound crosses {CPU_THRESHOLD:.0%} in {days_hi:.0f} day(s); point forecast stays below"
        elif now < RIGHTSIZE_P95 and fc_p95 < RIGHTSIZE_P95:
            rec = "rightsize"
            reason = f"p95 CPU stays below {RIGHTSIZE_P95:.0%} (now {now:.0%}, forecast {fc_p95:.0%})"
        else:
            rec = "ok"
            reason = f"p95 CPU {now:.0%} -> {fc_p95:.0%}, no threshold breach in {CAPACITY_HORIZON_D}d"
        if ratio > 2:
            reason += f"; memory requests are {ratio:.1f}x actual usage"
        rows.append({"machine_id": mid, "cpu_p95_now": now, "cpu_p95_forecast": fc_p95,
                     "growth_per_day": slope, "days_to_threshold": days,
                     "mem_alloc_ratio": ratio, "recommendation": rec, "reason": reason})
    return pd.DataFrame(rows)
