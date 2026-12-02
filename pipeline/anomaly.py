"""Unsupervised anomaly detection on univariate telemetry + label-based evaluation.

Detectors are fit only on the first `train_frac` of each series (assumed mostly
normal, like NAB's probationary period); labels are used ONLY to pick the alert
threshold (on calibration series) and to report precision/recall (on held-out series).
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def _roll(x: pd.Series, w: int):
    past = x.shift(1)  # only past values -> usable online
    return past.rolling(w, min_periods=w // 2)


def point_features(x: pd.Series, w: int = 36) -> pd.DataFrame:
    r = _roll(x, w)
    mean, std = r.mean(), r.std()
    std = std.where(std > 1e-9, 1e-9)
    return pd.DataFrame({
        "value": x,
        "diff": x.diff(),
        "z_mean": (x - mean) / std,
        "std_ratio": x.rolling(6).std() / std,
        "dev_from_max": x - r.max(),
    }).replace([np.inf, -np.inf], np.nan).fillna(0.0)


class RollingZScore:
    """Robust z-score vs. trailing median/MAD."""
    name = "rolling_zscore"

    def __init__(self, w: int = 36):
        self.w = w

        self.floor = 1e-9

    def fit(self, x: pd.Series):
        # MAD is 0 on flat stretches -> floor the scale with a fraction of the training spread
        self.floor = max(0.05 * float(np.nanstd(x)), 1e-6)
        return self

    def score(self, x: pd.Series) -> np.ndarray:
        r = _roll(x, self.w)
        med = r.median()
        mad = (x.shift(1) - med).abs().rolling(self.w, min_periods=self.w // 2).median()
        z = (x - med).abs() / np.maximum(1.4826 * mad, self.floor)
        return z.fillna(0).to_numpy()


class IForest:
    name = "isolation_forest"

    def __init__(self, w: int = 36):
        self.w = w
        self.m = IsolationForest(n_estimators=200, contamination="auto", random_state=0)

    def fit(self, x: pd.Series):
        self.m.fit(point_features(x, self.w))
        return self

    def score(self, x: pd.Series) -> np.ndarray:
        return -self.m.score_samples(point_features(x, self.w))  # higher = more anomalous


class ResidualCUSUM:
    """Drift / pattern-change detector.

    1) expected value = daily seasonal profile learned on the training head
       (median per time-of-day slot) -> residual = actual - expected
    2) two-sided CUSUM on standardised residuals: small deviations that keep
       pointing the same way accumulate until they cross the threshold.
    `w` is reused as the smoothing window (in samples) for the residual.
    """
    name = "residual_cusum"

    def __init__(self, w: int = 36, period: int = 288, k: float = 0.5):
        self.w, self.period, self.k = w, period, k

    def fit(self, x: pd.Series):
        n = len(x)
        slot = np.arange(n) % self.period
        prof = pd.Series(x.to_numpy()).groupby(slot).median()
        self.profile = prof.reindex(range(self.period)).fillna(float(x.median())).to_numpy()
        resid = x.to_numpy() - self.profile[slot]
        self.sigma = max(1.4826 * float(np.median(np.abs(resid - np.median(resid)))),
                         0.05 * float(np.std(x)), 1e-6)
        return self

    def _z(self, x: pd.Series) -> np.ndarray:
        n = len(x)
        resid = (x.to_numpy() - self.profile[np.arange(n) % self.period]) / self.sigma
        return pd.Series(resid).rolling(max(self.w // 6, 1), min_periods=1).mean().to_numpy()

    def _run(self, x: pd.Series, thr: float | None):
        z = self._z(x)
        sp = sm = 0.0
        out, alarm = np.empty(len(z)), np.zeros(len(z), dtype=bool)
        for i, v in enumerate(z):
            sp = max(0.0, sp + v - self.k)
            sm = max(0.0, sm - v - self.k)
            out[i] = max(sp, sm)
            if thr is not None and out[i] > thr:
                alarm[i] = True
                sp = sm = 0.0  # reset after an alarm so a new change can fire again
        return out, alarm

    def score(self, x: pd.Series) -> np.ndarray:
        return self._run(x, None)[0]

    def alarms(self, x: pd.Series, thr: float) -> np.ndarray:
        return self._run(x, thr)[1]


DETECTORS = {"rolling_zscore": RollingZScore, "isolation_forest": IForest, "residual_cusum": ResidualCUSUM}


def detect(x: pd.Series, detector: str, q, train_frac: float = 0.15):
    """Fit on head of series; alarm when score > mult * (q-quantile of training scores).

    q is (quantile, multiplier, window): the threshold adapts to each series' scale,
    and the rolling window is a hyper-parameter tuned on calibration series only.
    """
    q, mult, w = q
    n_train = max(int(len(x) * train_frac), 100)
    det = DETECTORS[detector](w).fit(x.iloc[:n_train])
    s = det.score(x)
    thr = np.quantile(s[:n_train], q) * mult
    alarm = det.alarms(x, thr) if hasattr(det, "alarms") else s > thr
    alarm[:n_train] = False
    return s, alarm, n_train


def to_events(ts: pd.Series, alarm: np.ndarray, gap: pd.Timedelta = pd.Timedelta("1h")):
    """Merge alarms closer than `gap` into events -> list of (start, end)."""
    t = ts[alarm].sort_values()
    if t.empty:
        return []
    events, start, prev = [], t.iloc[0], t.iloc[0]
    for cur in t.iloc[1:]:
        if cur - prev > gap:
            events.append((start, prev))
            start = cur
        prev = cur
    events.append((start, prev))
    return events


def event_scores(events, windows, after: pd.Timestamp) -> dict:
    """Event-level precision/recall (NAB-style windows), scored on event *onsets*.

    An alarm event is a true positive only if it starts inside a labelled window,
    so a detector cannot game recall by alarming continuously. Alarm time
    (hours) is tracked as well to expose noisy detectors.
    """
    windows = [(a, b) for a, b in windows if b >= after]
    inside = lambda t, w: w[0] <= t <= w[1]
    tp_w = sum(any(inside(e[0], w) for e in events) for w in windows)
    tp_e = sum(any(inside(e[0], w) for w in windows) for e in events)
    hours = sum((b - a).total_seconds() for a, b in events) / 3600
    return {"windows": len(windows), "windows_hit": tp_w, "events": len(events), "events_true": tp_e,
            "alarm_hours": hours}


def summarize(rows: list[dict]) -> dict:
    W = sum(r["windows"] for r in rows); Wh = sum(r["windows_hit"] for r in rows)
    E = sum(r["events"] for r in rows); Et = sum(r["events_true"] for r in rows)
    rec = Wh / W if W else 0.0
    prec = Et / E if E else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "events": E, "windows": W,
            "alarm_hours": sum(r["alarm_hours"] for r in rows)}


# ---------- NAB benchmark ----------
def load_nab(nab_dir: str):
    with open(os.path.join(nab_dir, "combined_windows.json")) as f:
        windows = json.load(f)
    series = {}
    for path in sorted(glob.glob(os.path.join(nab_dir, "*.csv"))):
        name = os.path.basename(path)
        df = pd.read_csv(path, parse_dates=["timestamp"])
        w = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in windows[f"realAWSCloudwatch/{name}"]]
        series[name] = (df, w)
    return series


def evaluate_on(series: dict, detector: str, q: float, train_frac: float = 0.15) -> dict:
    rows = []
    for name, (df, wins) in series.items():
        x = df["value"].astype(float).reset_index(drop=True)
        _, alarm, n_train = detect(x, detector, q, train_frac)
        ev = to_events(df["timestamp"], alarm)
        rows.append(event_scores(ev, wins, after=df["timestamp"].iloc[n_train]))
    return summarize(rows)


QGRID = [(q, m, w) for q in (0.99, 0.995, 0.999, 1.0) for m in (1.0, 1.25, 1.5, 2.0) for w in (12, 36, 144)]


def tune(series: dict, det: str, qs=QGRID):
    return max(qs, key=lambda q: evaluate_on(series, det, q)["f1"])


def nab_benchmark(nab_dir: str, qs=QGRID, seed: int = 0):
    """Series-level split: tune q on calibration half, report on test half (and swap)."""
    series = load_nab(nab_dir)
    names = sorted(series)
    rng = np.random.default_rng(seed)
    rng.shuffle(names)
    halves = [names[: len(names) // 2], names[len(names) // 2:]]
    results = []
    for det in DETECTORS:
        for k in (0, 1):  # 2-fold over series
            cal = {n: series[n] for n in halves[k]}
            test = {n: series[n] for n in halves[1 - k]}
            best_q = tune(cal, det, qs)
            res = evaluate_on(test, det, best_q)
            results.append({"detector": det, "fold": k, "q": best_q, **res})
    res = pd.DataFrame(results)
    agg = res.groupby("detector").agg(precision=("precision", "mean"), recall=("recall", "mean"),
                                      f1=("f1", "mean"), alarm_hours=("alarm_hours", "sum")).reset_index()
    # final params for production: tuned on all labelled series
    final = {det: tune(series, det, qs) for det in DETECTORS}
    return agg, res, final


def detect_events(ts: pd.Series, x: pd.Series, detector: str, params, train_frac=0.3) -> pd.DataFrame:
    """Production path: return one row per anomaly event."""
    x = x.reset_index(drop=True); ts = ts.reset_index(drop=True)
    s, alarm, _ = detect(x, detector, params, train_frac)
    rows = []
    for a, b in to_events(ts, alarm):
        m = (ts >= a) & (ts <= b)
        i = int(np.argmax(np.where(m, s, -np.inf)))
        rows.append({"ts": a, "ts_end": b, "value": float(x[i]), "score": float(s[i])})
    return pd.DataFrame(rows, columns=["ts", "ts_end", "value", "score"])


# ---------- synthetic injection on cluster telemetry ----------
def inject(x: pd.Series, ts: pd.Series, rng, start_frac=0.3, n=3):
    """Inject spikes / level shifts / stuck sensor; return series and windows."""
    x = np.array(x, dtype=float, copy=True)
    wins = []
    span = len(x)
    for _ in range(n):
        i = int(rng.integers(int(span * start_frac), span - 40))
        kind = rng.choice(["spike", "shift", "drop"])
        sd = max(np.nanstd(x), 0.02)
        if kind == "spike":
            L = int(rng.integers(2, 6)); x[i:i + L] += rng.uniform(4, 8) * sd
        elif kind == "shift":
            L = int(rng.integers(12, 36)); x[i:i + L] += rng.uniform(3, 5) * sd
        else:
            L = int(rng.integers(12, 36)); x[i:i + L] = 0.0  # host went idle / data loss
        wins.append((ts.iloc[i] - pd.Timedelta("30min"), ts.iloc[min(i + L, span - 1)] + pd.Timedelta("30min")))
    return pd.Series(x), wins


def synthetic_benchmark(metrics: pd.DataFrame, q_by_det: dict, n_machines: int = 40, seed: int = 1):
    rng = np.random.default_rng(seed)
    mids = rng.choice(metrics["machine_id"].unique(), size=n_machines, replace=False)
    out = []
    for det, q in q_by_det.items():
        rows = []
        for mid in mids:
            g = metrics[metrics["machine_id"] == mid].reset_index(drop=True)
            x, wins = inject(g["cpu_util"], g["ts"], np.random.default_rng(int(mid) % 2**32))
            _, alarm, n_train = detect(x, det, q, train_frac=0.3)
            rows.append(event_scores(to_events(g["ts"], alarm), wins, after=g["ts"].iloc[n_train]))
        out.append({"detector": det, **summarize(rows)})
    return pd.DataFrame(out)
