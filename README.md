# Cluster Capacity Insights

![architecture](docs/architecture/architecture.png)

Forecasting and anomaly detection for cloud-cluster telemetry. Results are **pre-computed in a
batch job**, stored in Postgres, and served to a read-only API, a Grafana dashboard and an
"advisor" endpoint.

![machine example](reports/figures/machine_example.png)

## Running on kind

The whole stack (Postgres, batch CronJob, FastAPI, Prometheus, Grafana) deployed with the Helm
chart on a local kind cluster (`WORKERS=2 ./scripts/kind-up.sh`, Apple Silicon, 4 CPU / 8 GB).
The batch job finished in about 6 minutes; pod status is in
[`docs/screenshots/kubectl_status.txt`](docs/screenshots/kubectl_status.txt).

**Cluster Capacity Insights** (`/d/capml`): results from the trace, May–June 2011. Machine 904000
gets a `scale_up` recommendation.

![Grafana dashboard](docs/screenshots/grafana_dashboard.png)

**Service health** (`/d/capml-service`): live PromQL panels for the API and how fresh the batch
results are. They are on a separate dashboard because the trace dashboard is fixed to 2011.

![Grafana service health](docs/screenshots/grafana_service_health.png)

## What it does

| Question an operator asks | Component | Output table |
|---|---|---|
| What will CPU look like over the next 24h? | Pooled gradient-boosting model (one model for all machines) | `forecasts` |
| Will this machine run out of CPU in the next 7 days? | Prophet trend + seasonality, then a p95 threshold rule; logistic breach classifier as a second opinion | `capacity_advice` |
| Is something off right now? | Rolling z-score, IsolationForest, residual CUSUM | `anomalies` |
| How good are these models? | Rolling-origin backtest, labelled anomaly benchmark | `model_metrics` |

## Architecture

The diagram at the top is generated from code. Editable source: [`docs/architecture/architecture.drawio`](docs/architecture/architecture.drawio)
(open in [diagrams.net](https://app.diagrams.net)); regenerate PNG/SVG/drawio with
`python docs/architecture/make_diagram.py`.

Every run writes a new `run_id`; consumers read the `latest_run` view, so the dashboard never
shows a half-written run.

## Data

* **Google cluster-usage trace 2011** (`gs://clusterdata-2011-2`): 29 days of task-level usage.
  Aggregated to machine level in 5-minute windows (task records are weighted by how much of the
  window they cover), normalised by machine capacity, deterministic sample of machines with
  `machine_id % 64 == 0`, 191 machines with ≥90% coverage, ~1.6M rows.
* **Numenta Anomaly Benchmark, `realAWSCloudwatch`**: 17 AWS CloudWatch series with labelled anomaly
  windows, used only to choose thresholds and to measure precision/recall.

## Results

### 24h-ahead CPU forecasting (4 rolling origins × 24 horizons × 191 machines)

| Model | MAE (util) | WAPE |
|---|---|---|
| Seasonal naive, same hour yesterday | 0.139 | 27.2% |
| Seasonal naive, same hour last week | 0.218 | 42.6% |
| Prophet, one model per machine | 0.163 | 32.0% |
| **Pooled GBM, one model for all machines** | **0.122** | **23.8%** |

![error by horizon](reports/figures/forecast_error_by_horizon.png)

* The pooled GBM is a *direct multi-horizon* model: each row is (machine, target hour, h) with
  features known at the forecast origin (last value, 6/24/168h rolling stats, value 24h and 168h
  before the target, time of day, h). One model learns from 191 machines at once.
* It is 12% better than the naive baseline overall and ~40% better for the first hours, but the
  advantage disappears near h=24, where "same hour yesterday" is hard to beat.
* Prophet loses to the naive baseline: per-machine series are bursty and only 29 days long.
  A test (`tests/test_pipeline.py`) checks that no feature can see data after the origin.

### Anomaly detection

![detectors](reports/figures/anomaly_detectors.png)

| Detector | NAB precision | NAB recall | NAB F1 | Injected anomalies F1 |
|---|---|---|---|---|
| Rolling robust z-score | 0.52 | 0.32 | 0.30 | 0.26 |
| IsolationForest (5 window features) | 0.25 | 0.35 | 0.29 | **0.60** |
| Residual CUSUM (drift) | 0.14 | 0.78 | 0.24 | 0.06 |

* Detectors are **unsupervised**: fit on the first 15% of each series (the NAB probationary
  period). Labels are only used to tune the threshold on half of the series and score the other
  half (2-fold, split by series, never by random points).
* Scoring is **onset-based**: an alarm event counts only if it *starts* inside a labelled
  window. The first version credited any overlap, and CUSUM reached F1 0.60 by alarming 74% of the
  time. The metric was fixed before any model was chosen.
* There is no single best detector: z-score is precise, IsolationForest handles short
  spikes and outages well, and CUSUM catches slow drifts but is noisy. All three are stored, and the
  dashboard filters by detector.

### Capacity advice (latest run)

| Recommendation | Rule | Machines |
|---|---|---|
| `scale_up` | p95 CPU already ≥ 80%, or the point forecast crosses it within 7 days | 33 |
| `watch` | only the upper 80% interval crosses it | 70 |
| `rightsize` | p95 now and forecast < 25% | 2 |
| `ok` | otherwise | 86 |

The reason string also flags machines whose memory requests are more than 2× their actual usage.

**Hold-out check of the advice.** Trained on the first 22 days, compared with what actually happened
in the last 7 (`reports/eval_extra.py`). 131 of 191 machines crossed 80% that week, during a
cluster-wide load surge the earlier weeks did not show.

| Rule | Flagged | Precision | Recall |
|---|---|---|---|
| Naive: already hot (p95 now ≥ 80%) | 13 | 1.00 | 0.10 |
| `scale_up` | 15 | 0.93 | 0.11 |
| `scale_up` + `watch` | 53 | 0.85 | 0.34 |

When it warns it is usually right; most of the surge was not foreseeable from 22 days of history.

### Breach classifier: "will this machine's daily p95 CPU cross 80% within 7 days?"

Samples are (machine, day) pairs: 15 features from the 7 days before the origin (p95/mean/max,
share of hot hours, p95 slope, memory, task count trend, cluster-wide load and its change),
label from the following 7 days. 4,393 samples.

Evaluated walk-forward over 9 origins: for each origin T, train only on origins whose label window
closed before T, pick the decision threshold on the most recent of those (inner time split), score T.
The rule baseline gets the same tuned threshold.

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Rule: p95 of last 7 days ≥ tuned threshold | 0.751 | 0.839 | 0.84 | 0.47 | 0.51 |
| **Logistic regression** | **0.754** | **0.840** | 0.91 | 0.41 | 0.50 |
| Gradient-boosted classifier | 0.679 | 0.795 | 0.88 | 0.36 | 0.46 |

* The classifier **matches but does not beat** a well-tuned one-feature rule. The base rate moved
  from ~24% to ~70% within three weeks, and 1.7k training samples are too few for the boosted
  model (it overfits; logistic regression does not).
* Kept as a second opinion: `capacity_advice.breach_prob_7d` (logistic) is stored next to the rule
  and shown in Grafana. Mean probability per tier: scale_up 0.96, watch 0.80, ok 0.47, rightsize 0.27.
* `tests/test_pipeline.py` checks that no training label window overlaps the evaluation origin.

### Prediction-interval calibration

Do the "80%" intervals contain the truth 80% of the time? (3 rolling origins × 24h × 191 machines)

| Interval | Coverage | Mean width |
|---|---|---|
| Pooled GBM quantiles (q10–q90) | 74.5% | 0.30 |
| Prophet 80% interval | 54.0% | 0.30 |
| **Pooled GBM + split-conformal** | **80.9%** | 0.37 |
| Prophet + split-conformal | 74.8% | 0.48 |

Split-conformal (CQR) widens each origin's interval by the 80% quantile of the errors seen at the
previous origin. The production 24h forecast applies the same margin (≈ 0.03), recorded in
`model_metrics` as `conformal_margin`.

## API

| Endpoint | Purpose |
|---|---|
| `GET /machines?recommendation=scale_up` | capacity advice, most urgent first |
| `GET /machines/{id}/forecast?horizon=24h\|7d` | pre-computed forecast with interval |
| `GET /anomalies?machine_id=&metric=` | anomaly events ranked by score |
| `GET /advisor/{id}` | readable briefing; numbers come from tables, optional Ollama only rephrases |
| `GET /runs/latest` | run metadata + all evaluation metrics |
| `GET /metrics` | Prometheus metrics (request rate/latency, run freshness, recommendation counts) |

## Run it

```bash
pip install -r requirements.txt
python pipeline/ingest_google_trace.py          # ~10 min, downloads 45 GB as a stream, keeps ~40 MB
curl -sL https://raw.githubusercontent.com/numenta/NAB/master/labels/combined_windows.json -o data/raw/nab/combined_windows.json
# + data/raw/nab/*.csv from NAB data/realAWSCloudwatch
docker compose up -d postgres
python -m pipeline.run                           # ~10 min on 4 cores
docker compose up -d api prometheus grafana      # Grafana: http://localhost:3000
pytest -q
```

Kubernetes on a laptop: `scripts/kind-up.sh` creates a kind cluster, mounts the aggregated data,
installs the chart, runs the batch once and waits for API, Prometheus and Grafana
(see [Running on kind](#running-on-kind)).

Chart: `deploy/helm/capml` (hourly CronJob with an idempotent ingest init container,
API Deployment with readiness probe and scrape annotations, demo Postgres StatefulSet, demo Prometheus with pod discovery and Grafana with the dashboard provisioned) and
`deploy/argocd-application.yaml` for GitOps.

## Limitations

* 29 days of history is short for capacity planning. The 7-day advice is checked on one
  held-out week only, and that week contains a regime change.
* The trace's timestamps are offsets; they are anchored to 2011-05-01 for readability.
* NAB is small (17 series, ~30 anomaly windows), so the F1 numbers have wide error bars.
