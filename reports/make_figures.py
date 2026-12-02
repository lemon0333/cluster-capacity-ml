"""Static figures for the README (from reports/ + Postgres)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import psycopg

C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": TXT2, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": TXT,
                     "axes.titlelocation": "left", "legend.frameon": False})
OUT = "reports/figures"

# 1) error by horizon
p = pd.read_parquet("reports/forecast_backtest_preds.parquet")
models = [("seasonal_naive_24h", "Seasonal naive (same hour yesterday)"), ("prophet", "Prophet (per machine)"),
          ("pooled_gbm", "Pooled GBM (all machines)")]
fig, ax = plt.subplots(figsize=(8, 4.2))
for (m, label), c in zip(models, [C[1], C[2], C[0]]):
    e = p.assign(err=(p[m] - p.y).abs()).groupby("h").apply(lambda g: g.err.sum() / g.y.abs().sum())
    ax.plot(e.index, e.values, color=c, lw=2, label=label)
    ax.annotate(label.split(" (")[0], (e.index[-1], e.values[-1]), xytext=(6, 0), textcoords="offset points",
                color=TXT, va="center", fontsize=9)
ax.set_title("24h-ahead CPU forecast error by horizon (4 rolling origins, 191 machines)")
ax.set_xlabel("hours ahead (h)"); ax.set_ylabel("WAPE")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_xlim(1, 29); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
fig.tight_layout(); fig.savefig(f"{OUT}/forecast_error_by_horizon.png", dpi=150)

# 2) example machine
with psycopg.connect("postgresql://capml:capml@localhost/capml") as c:
    mid = c.execute("SELECT machine_id FROM capacity_advice WHERE run_id=(SELECT run_id FROM latest_run) "
                    "AND recommendation='scale_up' AND days_to_threshold > 0 ORDER BY days_to_threshold LIMIT 1").fetchone()
    mid = mid[0] if mid else c.execute("SELECT machine_id FROM capacity_advice LIMIT 1").fetchone()[0]
    act = pd.read_sql("SELECT date_trunc('hour',ts) ts, avg(cpu_util) y FROM raw_metrics WHERE machine_id=%s "
                      "AND ts > '2011-05-16' GROUP BY 1 ORDER BY 1", c, params=(mid,))
    fc = pd.read_sql("SELECT ts, yhat, yhat_lower, yhat_upper, metric FROM forecasts WHERE run_id=(SELECT run_id FROM latest_run) "
                     "AND machine_id=%s ORDER BY ts", c, params=(mid,))
    ev = pd.read_sql("SELECT ts, value FROM anomalies WHERE run_id=(SELECT run_id FROM latest_run) AND machine_id=%s "
                     "AND metric='cpu_util' AND detector='isolation_forest' AND ts > '2011-05-16'", c, params=(mid,))
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.plot(act.ts, act.y, color=TXT2, lw=1.2, label="actual (hourly mean)")
l = fc[fc.metric == "cpu_util_7d"]
ax.fill_between(l.ts, l.yhat_lower, l.yhat_upper, color=C[2], alpha=0.18, lw=0)
ax.plot(l.ts, l.yhat, color=C[2], lw=2, label="Prophet 7-day (80% interval)")
s = fc[fc.metric == "cpu_util"]
ax.plot(s.ts, s.yhat, color=C[0], lw=2, label="Pooled GBM next 24h")
ax.scatter(ev.ts, ev.value, s=40, color=C[1], edgecolor="white", linewidth=1.5, zorder=5, label="IsolationForest event")
ax.axhline(0.8, color=TXT2, lw=1, ls="--"); ax.text(act.ts.iloc[0], 0.81, "80% scale-up threshold", color=TXT2, fontsize=9)
ax.set_title(f"Machine {mid}: CPU utilisation, forecasts and anomaly events")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.legend(loc="upper left", ncol=2)
fig.tight_layout(); fig.savefig(f"{OUT}/machine_example.png", dpi=150)

# 3) detectors
nab = pd.read_csv("reports/anomaly_nab.csv").set_index("detector")
syn = pd.read_csv("reports/anomaly_synthetic.csv").set_index("detector")
order = ["rolling_zscore", "isolation_forest", "residual_cusum"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, (df, title) in zip(axes, [(nab, "NAB AWS CloudWatch (held-out series)"), (syn, "Google trace + injected anomalies")]):
    x = range(len(order)); w = 0.26
    for k, (m, c) in enumerate(zip(["precision", "recall", "f1"], C)):
        ax.bar([i + (k - 1) * w for i in x], df.loc[order, m], width=w - 0.02, color=c, label=m)
    ax.set_xticks(list(x)); ax.set_xticklabels(["z-score", "IsolationForest", "residual CUSUM"])
    ax.set_title(title, fontsize=11); ax.set_ylim(0, 1)
axes[0].legend(loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUT}/anomaly_detectors.png", dpi=150)
print("ok", mid)
