"""Classification: will a machine's daily p95 CPU cross the threshold within the next 7 days?

Each sample is (machine, origin day d). Features use only data before d; the label
looks at days d .. d+6. Training uses origins whose label window ends before the
evaluation origin (time-based split, no overlap), so the model never sees the future.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import CPU_THRESHOLD

HORIZON_D = 7
FEATURES = ["p95_1d", "p95_3d", "p95_7d", "mean_7d", "std_7d", "max_7d", "frac_hot_7d",
            "slope_p95_7d", "p95_1d_minus_7d", "mem_util_7d", "mem_alloc_7d", "tasks_7d",
            "tasks_trend", "cluster_mean_1d", "cluster_mean_1d_minus_7d"]


def _slope(a: np.ndarray) -> float:
    a = a[~np.isnan(a)]
    if len(a) < 3:
        return 0.0
    x = np.arange(len(a))
    return float(np.polyfit(x, a, 1)[0])


def build_samples(metrics: pd.DataFrame, hourly: pd.DataFrame, min_history_d: int = 7) -> pd.DataFrame:
    hourly = hourly.copy()
    hourly["day"] = hourly["ts"].dt.floor("1D")
    daily_p95 = hourly.groupby(["machine_id", "day"])["y"].quantile(0.95).unstack()  # machine x day
    daily_mean = hourly.groupby(["machine_id", "day"])["y"].mean().unstack()
    hot = (hourly.assign(h=hourly["y"] >= CPU_THRESHOLD).groupby(["machine_id", "day"])["h"].mean().unstack())
    m = metrics.assign(day=metrics["ts"].dt.floor("1D"))
    mem = m.groupby(["machine_id", "day"])[["mem_util", "mem_alloc", "tasks"]].mean()
    cluster = daily_mean.mean(axis=0)
    days = list(daily_p95.columns)
    rows = []
    for i in range(min_history_d, len(days)):
        d = days[i]
        past = days[max(0, i - 7):i]
        fut = days[i:i + HORIZON_D]
        p95 = daily_p95[past]
        mm = mem.loc[(slice(None), past), :].groupby("machine_id").mean()
        tasks = mem["tasks"].unstack()[past]
        f = pd.DataFrame({
            "p95_1d": p95.iloc[:, -1], "p95_3d": p95.iloc[:, -3:].mean(axis=1), "p95_7d": p95.mean(axis=1),
            "mean_7d": daily_mean[past].mean(axis=1), "std_7d": daily_mean[past].std(axis=1),
            "max_7d": p95.max(axis=1), "frac_hot_7d": hot[past].mean(axis=1),
            "slope_p95_7d": p95.apply(lambda r: _slope(r.to_numpy()), axis=1),
            "mem_util_7d": mm["mem_util"], "mem_alloc_7d": mm["mem_alloc"], "tasks_7d": mm["tasks"],
            "tasks_trend": tasks.apply(lambda r: _slope(r.to_numpy()), axis=1),
        })
        f["p95_1d_minus_7d"] = f["p95_1d"] - f["p95_7d"]
        f["cluster_mean_1d"] = cluster[past[-1]]
        f["cluster_mean_1d_minus_7d"] = cluster[past[-1]] - cluster[past].mean()
        f["origin"] = d
        f["label_days"] = len(fut)
        f["future_max_p95"] = daily_p95[fut].max(axis=1) if fut else np.nan
        rows.append(f.reset_index())
    s = pd.concat(rows, ignore_index=True)
    s["label"] = (s["future_max_p95"] >= CPU_THRESHOLD).astype(int)
    return s


def models():
    return {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5)),
        "gbm_classifier": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                         l2_regularization=1.0, random_state=0),
    }


def _pr(y, flag):
    tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum()); fn = int((~flag & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return {"flagged": int(flag.sum()), "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def evaluate(samples: pd.DataFrame, test_origin: pd.Timestamp, threshold: float = 0.5):
    """Train on origins whose 7-day label window ends before test_origin; test on test_origin."""
    full = samples[samples["label_days"] == HORIZON_D]
    train = full[full["origin"] + pd.Timedelta(days=HORIZON_D) <= test_origin]
    test = full[full["origin"] == test_origin]
    y = test["label"].to_numpy()
    out, probs = [], {}
    for name, mdl in models().items():
        mdl.fit(train[FEATURES].fillna(0), train["label"])
        p = mdl.predict_proba(test[FEATURES].fillna(0))[:, 1]
        probs[name] = p
        out.append({"model": name, "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
                    **_pr(y, p >= threshold)})
    # rule baseline: already hot
    out.append({"model": "rule_already_hot", "roc_auc": roc_auc_score(y, test["p95_7d"]),
                "pr_auc": average_precision_score(y, test["p95_7d"]),
                **_pr(y, test["p95_7d"].to_numpy() >= CPU_THRESHOLD)})
    info = {"train_samples": len(train), "train_pos_rate": float(train["label"].mean()),
            "test_samples": len(test), "test_pos_rate": float(y.mean())}
    return pd.DataFrame(out), info, test.assign(**{f"prob_{k}": v for k, v in probs.items()})


def predict_latest(samples: pd.DataFrame, model_name: str = "gbm_classifier") -> pd.DataFrame:
    """Train on every fully-labelled origin, score the most recent origin (production path)."""
    full = samples[samples["label_days"] == HORIZON_D]
    last = samples["origin"].max()
    mdl = models()[model_name].fit(full[FEATURES].fillna(0), full["label"])
    cur = samples[samples["origin"] == last]
    return pd.DataFrame({"machine_id": cur["machine_id"].values,
                         "breach_prob_7d": mdl.predict_proba(cur[FEATURES].fillna(0))[:, 1]})


def rolling_eval(samples: pd.DataFrame, first_origin: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk forward over test origins. For each origin T: fit on origins whose label window ended
    before T, pick the decision threshold on the most recent of those origins (inner time split),
    then score T. A rule baseline ("p95 of the last 7 days >= tuned threshold") gets the same
    treatment, so the comparison is fair. Returns (summary, per_origin)."""
    full = samples[samples["label_days"] == HORIZON_D]
    origins = sorted(full["origin"].unique())
    start = pd.Timestamp(first_origin, tz="UTC") if first_origin else origins[len(origins) // 2]
    grid = np.linspace(0.05, 0.95, 19)
    rows = []
    for T in [o for o in origins if o >= start]:
        tr = full[full["origin"] + pd.Timedelta(days=HORIZON_D) <= T]
        te = full[full["origin"] == T]
        last = tr["origin"].max()
        fit, cal = tr[tr["origin"] < last], tr[tr["origin"] == last]
        if fit["label"].nunique() < 2 or te["label"].nunique() < 2:
            continue
        y = te["label"].to_numpy()
        for name, mdl in models().items():
            mdl.fit(fit[FEATURES].fillna(0), fit["label"])
            pc = mdl.predict_proba(cal[FEATURES].fillna(0))[:, 1]
            th = max(grid, key=lambda t: f1_score(cal["label"], pc >= t))
            mdl.fit(tr[FEATURES].fillna(0), tr["label"])
            p = mdl.predict_proba(te[FEATURES].fillna(0))[:, 1]
            rows.append({"origin": T, "model": name, "roc_auc": roc_auc_score(y, p),
                         "pr_auc": average_precision_score(y, p), "threshold": th, **_pr(y, p >= th)})
        rule_grid = np.linspace(0.3, 0.95, 27)
        th = max(rule_grid, key=lambda t: f1_score(cal["label"], cal["p95_7d"] >= t))
        rows.append({"origin": T, "model": "rule_p95_7d", "roc_auc": roc_auc_score(y, te["p95_7d"]),
                     "pr_auc": average_precision_score(y, te["p95_7d"]), "threshold": th,
                     **_pr(y, te["p95_7d"].to_numpy() >= th)})
    per = pd.DataFrame(rows)
    summary = per.groupby("model")[["roc_auc", "pr_auc", "precision", "recall", "f1"]].mean().reset_index()
    return summary, per
