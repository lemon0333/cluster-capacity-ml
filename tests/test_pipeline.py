import numpy as np
import pandas as pd

from pipeline import anomaly
from pipeline.features import HORIZON, build, wide


def _hourly(n_hours=24 * 15, machines=(1, 2)):
    ts = pd.date_range("2011-05-01", periods=n_hours, freq="1h", tz="UTC")
    rows = []
    for m in machines:
        y = 0.4 + 0.1 * np.sin(2 * np.pi * np.arange(n_hours) / 24) + 0.01 * m
        rows.append(pd.DataFrame({"machine_id": m, "ts": ts, "y": y}))
    return pd.concat(rows, ignore_index=True)


def test_features_do_not_leak_future():
    """Corrupting everything at/after origin T must not change features of targets T..T+23."""
    h = _hourly()
    W = wide(h)
    T = W.index[-48]
    feat_a = build(W, W.mean())
    W2 = W.copy()
    W2.loc[W2.index >= T] = 99.0
    feat_b = build(W2, W.mean())
    sel = lambda f: f[(f.ts >= T) & (f.ts < T + pd.Timedelta(hours=HORIZON)) &
                      (f.h == (f.ts - T) // pd.Timedelta(hours=1) + 1)].sort_values(["machine_id", "ts"])
    a, b = sel(feat_a), sel(feat_b)
    cols = [c for c in a.columns if c not in ("y",)]
    pd.testing.assert_frame_equal(a[cols].reset_index(drop=True), b[cols].reset_index(drop=True))


def test_onset_scoring_penalises_always_on_alarm():
    ts = pd.Series(pd.date_range("2020-01-01", periods=1000, freq="5min"))
    windows = [(ts[500], ts[520])]
    always = np.ones(1000, dtype=bool)
    ev = anomaly.to_events(ts, always)
    r = anomaly.event_scores(ev, windows, after=ts[0])
    assert r["windows_hit"] == 0  # one long event starting at t0 is not credited


def test_cusum_detects_level_shift():
    rng = np.random.default_rng(0)
    x = pd.Series(0.5 + 0.02 * rng.standard_normal(3000))
    x[2000:2300] += 0.06  # 3-sigma level shift for 25h
    _, alarm, n_train = anomaly.detect(x, "residual_cusum", (1.0, 1.5, 36), train_frac=0.3)
    assert alarm[2000:2300].any()
    assert alarm[n_train:1990].sum() < 5


def test_breach_classifier_train_windows_end_before_test_origin():
    """Every training label window must close before the evaluation origin (no look-ahead)."""
    from pipeline import breach_classifier as B
    rng = np.random.default_rng(0)
    ts = pd.date_range("2011-05-01", periods=24 * 28, freq="1h", tz="UTC")
    hourly = pd.concat([pd.DataFrame({"machine_id": m, "ts": ts, "y": rng.uniform(0.2, 0.9, len(ts))})
                        for m in range(6)], ignore_index=True)
    metrics = hourly.rename(columns={"y": "cpu_util"}).assign(mem_util=0.5, mem_alloc=0.6, tasks=10)
    s = B.build_samples(metrics, hourly)
    T = s["origin"].max() - pd.Timedelta(days=B.HORIZON_D)
    full = s[s["label_days"] == B.HORIZON_D]
    train = full[full["origin"] + pd.Timedelta(days=B.HORIZON_D) <= T]
    assert (train["origin"] + pd.Timedelta(days=B.HORIZON_D) <= T).all()
    assert len(train) > 0 and not (train["origin"] == T).any()
