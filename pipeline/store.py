"""Postgres persistence (bulk COPY)."""
import json

import numpy as np
import pandas as pd
import psycopg

from .config import DB_URL


def connect():
    return psycopg.connect(DB_URL)


def apply_schema(conn, path="sql/schema.sql"):
    with open(path) as f:
        conn.execute(f.read())
    conn.commit()


def copy_df(conn, table: str, df: pd.DataFrame):
    cols = list(df.columns)
    with conn.cursor() as cur, cur.copy(f"COPY {table} ({', '.join(cols)}) FROM STDIN") as cp:
        for row in df.itertuples(index=False):
            cp.write_row([None if (isinstance(v, float) and np.isnan(v)) else
                          (int(v) if isinstance(v, np.integer) else v) for v in row])


def replace_raw(conn, metrics: pd.DataFrame, machines: pd.DataFrame):
    conn.execute("TRUNCATE raw_metrics, machines")
    copy_df(conn, "machines", machines.astype({"platform": str}))
    copy_df(conn, "raw_metrics", metrics)
    conn.commit()


def start_run(conn, params: dict) -> int:
    rid = conn.execute("INSERT INTO model_runs (params) VALUES (%s) RETURNING run_id",
                       (json.dumps(params),)).fetchone()[0]
    conn.commit()
    return rid


def finish_run(conn, run_id: int, status="success"):
    conn.execute("UPDATE model_runs SET status=%s, finished_at=now() WHERE run_id=%s", (status, run_id))
    conn.commit()


def write(conn, table: str, run_id: int, df: pd.DataFrame):
    if df.empty:
        return
    copy_df(conn, table, df.assign(run_id=run_id))
    conn.commit()
