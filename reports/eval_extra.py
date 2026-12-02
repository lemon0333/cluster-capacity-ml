"""Extra validation: (1) prediction-interval coverage, (2) 7-day hold-out check of capacity advice."""
import logging
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import capacity, forecast  # noqa: E402
from pipeline.config import CPU_THRESHOLD
from pipeline.data import build_metrics, to_hourly
from pipeline.features import HORIZON, build, wide

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)


def interval_coverage(hourly, n_origins=4, step_h=48):
    W = wide(hourly)
    end = W.index.max() + pd.Timedelta(hours=1)
    rows = []
    for T in [end - pd.Timedelta(hours=HORIZON + step_h * k) for k in range(n_origins)][::-1]:
        feat = build(W, W[W.index < T].mean())
        tr = feat[feat.ts < T]
        te = feat[(feat.ts >= T) & (feat.ts < T + pd.Timedelta(hours=HORIZON))]
        te = te[te.h == (te.ts - T) // pd.Timedelta(hours=1) + 1].dropna(subset=["y"])
        g = forecast.PooledGBM().fit(tr).predict(te)
        p = te[["machine_id", "ts", "h", "y"]].reset_index(drop=True).join(g.reset_index(drop=True))
        fut = {m: d.ts.values for m, d in te.groupby("machine_id")}
        pf = forecast.prophet_forecast(hourly[hourly.ts < T], fut)
        p = p.merge(pf.rename(columns={"yhat": "p_yhat", "yhat_lower": "p_lo", "yhat_upper": "p_hi"}),
                    on=["machine_id", "ts"])
        p["origin"] = T
        rows.append(p)
    for k in range(1, len(rows)):
        prev, cur = rows[k - 1], rows[k]
        for lo, hi, tag in (("yhat_lower", "yhat_upper", "g"), ("p_lo", "p_hi", "p")):
            score = np.maximum(prev[lo] - prev.y, prev.y - prev[hi])
            n = len(score)
            q = float(np.quantile(score, min(1.0, np.ceil((n + 1) * 0.8) / n)))
            cur[f"{tag}_cqr_lo"], cur[f"{tag}_cqr_hi"] = cur[lo] - q, cur[hi] + q
    p = pd.concat(rows[1:])  # origin 0 has no calibration data
    # split-conformal (CQR) recalibration: widen origin k's interval by the 80% quantile of the
    # non-conformity scores observed at origin k-1, so only past errors are used
    p = p.sort_values("origin") if "origin" in p else p
    cov = lambda lo, hi: float(((p.y >= p[lo]) & (p.y <= p[hi])).mean())
    width = lambda lo, hi: float((p[hi] - p[lo]).mean())
    return pd.DataFrame([
        {"model": "pooled_gbm (q10-q90)", "nominal": 0.8, "coverage": cov("yhat_lower", "yhat_upper"),
         "mean_width": width("yhat_lower", "yhat_upper")},
        {"model": "prophet (80% interval)", "nominal": 0.8, "coverage": cov("p_lo", "p_hi"),
         "mean_width": width("p_lo", "p_hi")},
        {"model": "pooled_gbm + conformal", "nominal": 0.8, "coverage": cov("g_cqr_lo", "g_cqr_hi"),
         "mean_width": width("g_cqr_lo", "g_cqr_hi")},
        {"model": "prophet + conformal", "nominal": 0.8, "coverage": cov("p_cqr_lo", "p_cqr_hi"),
         "mean_width": width("p_cqr_lo", "p_cqr_hi")},
    ]), p


def capacity_holdout(metrics, hourly, days=7):
    T = hourly.ts.max() + pd.Timedelta(hours=1) - pd.Timedelta(days=days)
    train_h, train_m = hourly[hourly.ts < T], metrics[metrics.ts < T]
    fut = {m: pd.date_range(T, periods=24 * days, freq="1h") for m in train_h.machine_id.unique()}
    fc = forecast.prophet_forecast(train_h, fut)
    adv = capacity.advise(train_h, fc, train_m)
    actual = capacity.daily_p95(hourly[hourly.ts >= T]).groupby("machine_id").p95.max().rename("actual_max_daily_p95")
    df = adv.merge(actual, on="machine_id")
    df["breached"] = df.actual_max_daily_p95 >= CPU_THRESHOLD
    # naive rule for comparison: "flag it if it is already hot" (p95 of last 7 days >= threshold)
    df["naive_flag"] = df.cpu_p95_now >= CPU_THRESHOLD

    def pr(flag):
        tp = int((flag & df.breached).sum()); fp = int((flag & ~df.breached).sum())
        fn = int((~flag & df.breached).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
        return {"flagged": int(flag.sum()), "tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec,
                "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}

    res = pd.DataFrame([
        {"rule": "naive: already hot (p95 now >= 80%)", **pr(df.naive_flag)},
        {"rule": "scale_up", **pr(df.recommendation == "scale_up")},
        {"rule": "scale_up + watch", **pr(df.recommendation.isin(["scale_up", "watch"]))},
    ])
    by_rec = df.groupby("recommendation").agg(machines=("machine_id", "size"),
                                              breached=("breached", "sum")).reset_index()
    return res, by_rec, int(df.breached.sum()), len(df)


if __name__ == "__main__":
    metrics, _ = build_metrics()
    hourly = to_hourly(metrics)
    cov, _ = interval_coverage(hourly)
    cov.to_csv("reports/interval_coverage.csv", index=False)
    print(cov.round(3).to_string(index=False))
    res, by_rec, nb, n = capacity_holdout(metrics, hourly)
    res.to_csv("reports/capacity_holdout.csv", index=False)
    by_rec.to_csv("reports/capacity_holdout_by_rec.csv", index=False)
    print(f"\nmachines whose daily p95 actually crossed 80% in the held-out 7 days: {nb}/{n}")
    print(res.round(3).to_string(index=False)); print(by_rec.to_string(index=False))
