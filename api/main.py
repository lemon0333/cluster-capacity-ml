"""Read-only API over pre-computed results (latest successful pipeline run)."""
import json
import os
import time
import urllib.request
from contextlib import contextmanager

import psycopg
from fastapi import FastAPI, HTTPException, Query, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from psycopg.rows import dict_row

DB_URL = os.getenv("DATABASE_URL", "postgresql://capml:capml@localhost:5432/capml")
OLLAMA_URL = os.getenv("OLLAMA_URL")  # e.g. http://ollama:11434 ; optional
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

app = FastAPI(title="Cluster Capacity Insights", version="1.0")

REQS = Counter("capml_http_requests_total", "HTTP requests", ["route", "status"])
LAT = Histogram("capml_http_request_seconds", "Request latency", ["route"])
RUN_AGE = Gauge("capml_latest_run_age_seconds", "Seconds since latest successful pipeline run")
RECS = Gauge("capml_capacity_recommendations", "Machines per recommendation", ["recommendation"])
ANOM = Gauge("capml_anomaly_events", "Anomaly events in latest run", ["metric"])


@contextmanager
def db():
    with psycopg.connect(DB_URL, row_factory=dict_row) as conn:
        yield conn


def q(sql: str, params=()):
    with db() as c:
        return c.execute(sql, params).fetchall()


LATEST = "(SELECT run_id FROM latest_run)"


@app.middleware("http")
async def metrics_mw(request: Request, call_next):
    t = time.perf_counter()
    resp = await call_next(request)
    route = request.scope.get("route")
    path = route.path if route else "unmatched"
    LAT.labels(path).observe(time.perf_counter() - t)
    REQS.labels(path, str(resp.status_code)).inc()
    return resp


@app.get("/healthz")
def healthz():
    q("SELECT 1")
    return {"ok": True}


@app.get("/runs/latest")
def latest_run():
    rows = q(f"SELECT * FROM model_runs WHERE run_id = {LATEST}")
    if not rows:
        raise HTTPException(404, "no successful run yet")
    m = q(f"SELECT task, model, metric, value FROM model_metrics WHERE run_id = {LATEST} ORDER BY 1,2,3")
    return {**rows[0], "metrics": m}


@app.get("/machines")
def machines(recommendation: str | None = None, limit: int = Query(50, le=500)):
    sql = f"SELECT * FROM capacity_advice WHERE run_id = {LATEST}"
    params: list = []
    if recommendation:
        sql += " AND recommendation = %s"
        params.append(recommendation)
    sql += " ORDER BY days_to_threshold NULLS LAST, cpu_p95_forecast DESC LIMIT %s"
    params.append(limit)
    return q(sql, params)


@app.get("/machines/{machine_id}/forecast")
def machine_forecast(machine_id: int, horizon: str = Query("24h", pattern="^(24h|7d)$")):
    metric = "cpu_util" if horizon == "24h" else "cpu_util_7d"
    rows = q(f"""SELECT ts, yhat, yhat_lower, yhat_upper, model FROM forecasts
                 WHERE run_id = {LATEST} AND machine_id = %s AND metric = %s ORDER BY ts""",
             (machine_id, metric))
    if not rows:
        raise HTTPException(404, "unknown machine")
    return rows


@app.get("/anomalies")
def anomalies(machine_id: int | None = None, metric: str | None = None, limit: int = Query(100, le=1000)):
    sql = f"SELECT * FROM anomalies WHERE run_id = {LATEST}"
    params: list = []
    if machine_id is not None:
        sql += " AND machine_id = %s"; params.append(machine_id)
    if metric:
        sql += " AND metric = %s"; params.append(metric)
    sql += " ORDER BY score DESC LIMIT %s"; params.append(limit)
    return q(sql, params)


def _facts(machine_id: int) -> dict:
    adv = q(f"SELECT * FROM capacity_advice WHERE run_id = {LATEST} AND machine_id = %s", (machine_id,))
    if not adv:
        raise HTTPException(404, "unknown machine")
    ev = q(f"""SELECT metric, ts, ts_end, value, score FROM anomalies
               WHERE run_id = {LATEST} AND machine_id = %s ORDER BY score DESC LIMIT 5""", (machine_id,))
    return {"advice": adv[0], "top_anomalies": ev}


def _template(f: dict) -> str:
    a = f["advice"]
    s = (f"Machine {a['machine_id']}: recommendation **{a['recommendation']}**. {a['reason']}. "
         f"p95 CPU now {a['cpu_p95_now']:.0%}, forecast {a['cpu_p95_forecast']:.0%} "
         f"(trend {a['growth_per_day']*100:+.2f} pp/day).")
    if f["top_anomalies"]:
        e = f["top_anomalies"][0]
        s += f" {len(f['top_anomalies'])} notable anomaly event(s); strongest on {e['metric']} at {e['ts']:%Y-%m-%d %H:%M}."
    return s


@app.get("/advisor/{machine_id}")
def advisor(machine_id: int):
    """Human-readable advice. Facts come from pre-computed tables; an optional local LLM
    (Ollama) only rephrases them, so the numbers are never hallucinated."""
    facts = _facts(machine_id)
    summary, source = _template(facts), "template"
    if OLLAMA_URL:
        prompt = ("You are an SRE capacity advisor. Rewrite these facts as a 3-sentence briefing for an "
                  "on-call engineer. Do not invent numbers.\n\n" + json.dumps(facts, default=str))
        try:
            req = urllib.request.Request(f"{OLLAMA_URL}/api/generate", method="POST",
                                         data=json.dumps({"model": OLLAMA_MODEL, "prompt": prompt,
                                                          "stream": False}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                summary, source = json.load(r)["response"].strip(), f"ollama:{OLLAMA_MODEL}"
        except Exception:  # fall back to deterministic template
            pass
    return {"machine_id": machine_id, "summary": summary, "source": source, "facts": facts}


@app.get("/metrics")
def metrics():
    try:
        r = q("SELECT extract(epoch FROM now() - finished_at) AS age FROM model_runs WHERE run_id = (SELECT run_id FROM latest_run)")
        if r:
            RUN_AGE.set(r[0]["age"])
        for row in q(f"SELECT recommendation, count(*) n FROM capacity_advice WHERE run_id = {LATEST} GROUP BY 1"):
            RECS.labels(row["recommendation"]).set(row["n"])
        for row in q(f"SELECT metric, count(*) n FROM anomalies WHERE run_id = {LATEST} GROUP BY 1"):
            ANOM.labels(row["metric"]).set(row["n"])
    except Exception:
        pass
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
