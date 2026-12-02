#!/usr/bin/env bash
# Local end-to-end demo on kind: build image, install the Helm chart, run the batch once,
# and port-forward the API (8000), Grafana (3000) and Prometheus (9090).
set -euo pipefail
cd "$(dirname "$0")/.."
CLUSTER=${CLUSTER:-capml}
test -d data/raw/task_usage_agg || { echo "missing data/raw/task_usage_agg (run pipeline/ingest_google_trace.py)"; exit 1; }
if ! kind get clusters | grep -qx "$CLUSTER"; then
  sed "s|__DATA_DIR__|$(pwd)/data|" deploy/kind-config.yaml > /tmp/capml-kind.yaml
  kind create cluster --name "$CLUSTER" --config /tmp/capml-kind.yaml
fi
docker build -t capml:latest .
kind load docker-image capml:latest --name "$CLUSTER"
helm upgrade --install capml deploy/helm/capml -n capml --create-namespace \
  --set pipeline.dataHostPath=/capml-data --set pipeline.workers=${WORKERS:-2}
kubectl -n capml rollout status statefulset/capml-postgres --timeout=180s
JOB=capml-pipeline-manual-$(date +%s)
kubectl -n capml create job "$JOB" --from=cronjob/capml-pipeline
echo "waiting for batch job $JOB (≈10-20 min) ..."
kubectl -n capml wait --for=condition=complete "job/$JOB" --timeout=45m
kubectl -n capml rollout status deploy/capml-api deploy/capml-grafana deploy/capml-prometheus --timeout=180s
echo "ready. port-forward with:"
echo "  kubectl -n capml port-forward svc/capml-api 8000 & kubectl -n capml port-forward svc/capml-grafana 3000 & kubectl -n capml port-forward svc/capml-prometheus 9090 &"
