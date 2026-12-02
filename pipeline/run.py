"""Batch pipeline: load -> features -> forecast/anomaly/capacity -> evaluate -> Postgres.

Usage: python -m pipeline.run [--skip-raw] [--no-prophet-eval]
"""
import argparse
import logging
import os
import time

import pandas as pd

from . import anomaly, breach_classifier, capacity, forecast, store
from .config import CAPACITY_HORIZON_D, DATA_DIR
from .data import build_metrics, to_hourly

log = logging.getLogger("pipeline")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-raw", action="store_true", help="don't reload raw_metrics")
    ap.add_argument("--no-prophet-eval", action="store_true")
    ap.add_argument("--workers", type=int, default=int(os.getenv("WORKERS", "4")))
    ap.add_argument("--reports", default="reports")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    os.makedirs(a.reports, exist_ok=True)
    t0 = time.time()

    metrics, machines = build_metrics()
    log.info("metrics: %d rows, %d machines", len(metrics), metrics.machine_id.nunique())
    conn = store.connect()
    store.apply_schema(conn)
    if not a.skip_raw:
        store.replace_raw(conn, metrics, machines)
        log.info("raw metrics loaded")
    run_id = store.start_run(conn, vars(a))
    try:
        hourly = to_hourly(metrics, "cpu_util")
        mm = []

        # 1) forecasting backtest
        fc_metrics, fc_preds = forecast.rolling_origin_eval(
            hourly, with_prophet=not a.no_prophet_eval, workers=a.workers)
        fc_metrics.to_csv(f"{a.reports}/forecast_backtest.csv", index=False)
        fc_preds.to_parquet(f"{a.reports}/forecast_backtest_preds.parquet", index=False)
        log.info("forecast backtest\n%s", fc_metrics)
        for r in fc_metrics.to_dict("records"):
            mm += [{"task": "forecast_24h", "model": r["model"], "metric": k, "value": r[k]}
                   for k in ("MAE", "RMSE", "WAPE")]

        # 2) production forecasts: 24h pooled GBM + 7d Prophet (for capacity)
        margin = forecast.conformal_margin(fc_preds)
        short = forecast.forecast_next(hourly).assign(metric="cpu_util", model="pooled_gbm")
        short["yhat_lower"] = (short["yhat_lower"] - margin).clip(lower=0)
        short["yhat_upper"] = short["yhat_upper"] + margin
        mm.append({"task": "forecast_24h", "model": "pooled_gbm", "metric": "conformal_margin", "value": margin})
        fut = {mid: pd.date_range(g.ts.max() + pd.Timedelta(hours=1), periods=24 * CAPACITY_HORIZON_D, freq="1h")
               for mid, g in hourly.groupby("machine_id")}
        long = forecast.prophet_forecast(hourly, fut, workers=a.workers)
        store.write(conn, "forecasts", run_id, short)
        store.write(conn, "forecasts", run_id, long.assign(metric="cpu_util_7d", model="prophet"))

        # 3) anomaly detection: benchmark on labelled NAB data, then apply to cluster telemetry
        nab_agg, nab_folds, params = anomaly.nab_benchmark(os.path.join(DATA_DIR, "raw", "nab"))
        nab_folds.to_csv(f"{a.reports}/anomaly_nab_folds.csv", index=False)
        syn = anomaly.synthetic_benchmark(metrics, params)
        log.info("NAB\n%s\nsynthetic\n%s\nparams %s", nab_agg, syn, params)
        for name, df in (("anomaly_nab", nab_agg), ("anomaly_synthetic", syn)):
            df.to_csv(f"{a.reports}/{name}.csv", index=False)
            for r in df.to_dict("records"):
                mm += [{"task": name, "model": r["detector"], "metric": k, "value": r[k]}
                       for k in ("precision", "recall", "f1")]
        # all detectors are stored: spike detectors (z-score/IForest) and the drift detector
        # (residual CUSUM) answer different questions; the dashboard filters by detector
        events = []
        for mid, g in metrics.groupby("machine_id"):
            for col in ("cpu_util", "mem_util"):
                for det, prm in params.items():
                    ev = anomaly.detect_events(g["ts"], g[col], det, prm)
                    events.append(ev.assign(machine_id=mid, metric=col, detector=det))
        events = pd.concat(events, ignore_index=True)
        store.write(conn, "anomalies", run_id, events)
        log.info("anomaly events stored: %s", events.groupby("detector").size().to_dict())

        # 4) capacity advice
        adv = capacity.advise(hourly, long, metrics)

        # 5) classification: P(daily p95 CPU crosses the threshold within 7 days)
        samples = breach_classifier.build_samples(metrics, hourly)
        cls_sum, cls_per = breach_classifier.rolling_eval(samples)
        cls_per.to_csv(f"{a.reports}/breach_classifier_per_origin.csv", index=False)
        cls_sum.to_csv(f"{a.reports}/breach_classifier.csv", index=False)
        log.info("breach classifier (walk-forward)\n%s", cls_sum)
        for r in cls_sum.to_dict("records"):
            mm += [{"task": "breach_7d", "model": r["model"], "metric": k, "value": r[k]}
                   for k in ("roc_auc", "pr_auc", "precision", "recall", "f1")]
        prob = breach_classifier.predict_latest(samples, "logistic_regression")
        adv = adv.merge(prob, on="machine_id", how="left")
        store.write(conn, "capacity_advice", run_id, adv)
        log.info("capacity advice: %s", adv.recommendation.value_counts().to_dict())

        store.write(conn, "model_metrics", run_id, pd.DataFrame(mm))
        store.finish_run(conn, run_id)
        log.info("run %d finished in %.0fs", run_id, time.time() - t0)
    except Exception:
        store.finish_run(conn, run_id, "failed")
        raise


if __name__ == "__main__":
    main()
