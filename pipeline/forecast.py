"""Forecasting models + rolling-origin evaluation."""
import logging
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import FEATURES, HORIZON, build, future_frame, wide

log = logging.getLogger(__name__)


# ---------- metrics ----------
def score(y, yhat) -> dict:
    y, yhat = np.asarray(y), np.asarray(yhat)
    err = yhat - y
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "WAPE": float(np.sum(np.abs(err)) / np.sum(np.abs(y))),  # robust MAPE alternative
    }


# ---------- models ----------
def seasonal_naive(df_feat: pd.DataFrame, lag: int) -> np.ndarray:
    return df_feat[f"lag_{lag}"].to_numpy()


class PooledGBM:
    """One gradient-boosting model shared by all machines (global model)."""

    def __init__(self, quantiles=(0.1, 0.9)):
        kw = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                  random_state=0)
        self.point = HistGradientBoostingRegressor(loss="absolute_error", **kw)
        self.q = {q: HistGradientBoostingRegressor(loss="quantile", quantile=q, **kw) for q in quantiles}

    def fit(self, df: pd.DataFrame, max_rows: int = 600_000):
        d = df.dropna(subset=["y"])
        if len(d) > max_rows:
            d = d.sample(max_rows, random_state=0)
        X, y = d[FEATURES], d["y"]
        self.point.fit(X, y)
        for m in self.q.values():
            m.fit(X, y)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[FEATURES]
        out = pd.DataFrame({"yhat": self.point.predict(X)}, index=df.index)
        lo, hi = sorted(self.q)
        out["yhat_lower"] = np.minimum(self.q[lo].predict(X), out["yhat"])
        out["yhat_upper"] = np.maximum(self.q[hi].predict(X), out["yhat"])
        return out.clip(lower=0)


def _prophet_one(args):
    mid, train, future_ts = args
    future_ts = pd.DatetimeIndex(future_ts)
    if future_ts.tz is None:
        future_ts = future_ts.tz_localize("UTC")
    from prophet import Prophet
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=False,
                    changepoint_prior_scale=0.01, interval_width=0.8)
        m.fit(train.rename(columns={"ts": "ds"}).assign(ds=lambda d: d["ds"].dt.tz_localize(None))[["ds", "y"]])
        fc = m.predict(pd.DataFrame({"ds": future_ts.tz_localize(None)}))
    return pd.DataFrame({"machine_id": mid, "ts": future_ts,
                         "yhat": fc["yhat"].clip(lower=0).values,
                         "yhat_lower": fc["yhat_lower"].clip(lower=0).values,
                         "yhat_upper": fc["yhat_upper"].values})


def prophet_forecast(hourly: pd.DataFrame, future: dict, workers: int = 4) -> pd.DataFrame:
    """future: machine_id -> DatetimeIndex to predict. Fits one Prophet per machine."""
    jobs = [(mid, g[["ts", "y"]], future[mid]) for mid, g in hourly.groupby("machine_id") if mid in future]
    with ProcessPoolExecutor(workers) as ex:
        return pd.concat(ex.map(_prophet_one, jobs, chunksize=4), ignore_index=True)


# ---------- evaluation ----------
def rolling_origin_eval(hourly: pd.DataFrame, n_origins: int = 4, step_h: int = 48,
                        with_prophet: bool = True, workers: int = 4):
    """Backtest: for each origin T, train on targets < T and predict [T, T+24h).

    Returns (metrics_df, predictions_df).
    """
    W = wide(hourly)
    end = W.index.max() + pd.Timedelta(hours=1)
    origins = [end - pd.Timedelta(hours=HORIZON + step_h * k) for k in range(n_origins)][::-1]
    preds = []
    for T in origins:
        mm = W[W.index < T].mean()
        feat = build(W, mm)
        tr = feat[feat["ts"] < T]
        te = feat[(feat["ts"] >= T) & (feat["ts"] < T + pd.Timedelta(hours=HORIZON))]
        te = te[te["h"] == (te["ts"] - T) // pd.Timedelta(hours=1) + 1].dropna(subset=["y"])
        p = te[["machine_id", "ts", "h", "y"]].copy()
        p["origin"] = T
        p["seasonal_naive_24h"] = te["lag_24"].values
        p["seasonal_naive_168h"] = te["lag_168"].values
        g = PooledGBM().fit(tr).predict(te)
        p["pooled_gbm"] = g["yhat"].values
        p["gbm_lower"], p["gbm_upper"] = g["yhat_lower"].values, g["yhat_upper"].values
        if with_prophet:
            train = hourly[hourly["ts"] < T]
            fut = {mid: g["ts"].values for mid, g in te.groupby("machine_id")}
            pf = prophet_forecast(train, fut, workers=workers)
            p = p.merge(pf[["machine_id", "ts", "yhat"]].rename(columns={"yhat": "prophet"}),
                        on=["machine_id", "ts"], how="left")
        log.info("origin %s done", T)
        preds.append(p)
    preds = pd.concat(preds, ignore_index=True).dropna()
    models = [c for c in ["seasonal_naive_24h", "seasonal_naive_168h", "pooled_gbm", "prophet"] if c in preds]
    rows = [{"model": m, **score(preds["y"], preds[m])} for m in models]
    return pd.DataFrame(rows), preds


def forecast_next(hourly: pd.DataFrame, hours: int = HORIZON) -> pd.DataFrame:
    """Production 24h forecast with the pooled GBM, trained on all history."""
    W = wide(hourly)
    T = W.index.max() + pd.Timedelta(hours=1)
    feat = build(future_frame(W, hours), W.mean())
    model = PooledGBM().fit(feat[feat["ts"] < T])
    fut = feat[feat["ts"] >= T]
    fut = fut[fut["h"] == (fut["ts"] - T) // pd.Timedelta(hours=1) + 1]
    return pd.concat([fut[["machine_id", "ts"]].reset_index(drop=True),
                      model.predict(fut).reset_index(drop=True)], axis=1)


def conformal_margin(preds: pd.DataFrame, level: float = 0.8) -> float:
    """Split-conformal (CQR) margin from the most recent backtest origin: how much the
    GBM quantile interval must be widened so that `level` of past outcomes fall inside."""
    last = preds[preds["origin"] == preds["origin"].max()]
    score = np.maximum(last["gbm_lower"] - last["y"], last["y"] - last["gbm_upper"])
    n = len(score)
    return float(np.quantile(score, min(1.0, np.ceil((n + 1) * level) / n)))
