"""Download Google cluster-trace 2011-2 task_usage and aggregate to machine x 5-min windows.

Each of the 500 part files (~90MB gz) is streamed, filtered to a deterministic
machine sample (machine_id % MOD == 0, ~200 machines), and summed per
(machine, 5-minute window). Only the small aggregate is kept on disk.
"""
import argparse
import io
import os
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

BASE = "https://storage.googleapis.com/clusterdata-2011-2"
WINDOW_US = 300 * 1_000_000
COLS = [0, 1, 4, 5, 6, 7, 10, 13]
NAMES = ["start_us", "end_us", "machine_id", "cpu_rate", "canonical_mem", "assigned_mem", "max_mem", "max_cpu"]


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def process_part(args):
    i, mod, out_dir = args
    out = os.path.join(out_dir, f"part-{i:05d}.parquet")
    if os.path.exists(out):
        return i, "skip"
    raw = fetch(f"{BASE}/task_usage/part-{i:05d}-of-00500.csv.gz")
    df = pd.read_csv(io.BytesIO(raw), compression="gzip", header=None, usecols=COLS, names=None)
    df.columns = NAMES
    df = df.dropna(subset=["machine_id"])
    df = df[df["machine_id"].astype("int64") % mod == 0]
    df["window"] = (df["start_us"] // WINDOW_US).astype("int64")
    # Records can be shorter than 5 min (task restarts); weight by covered fraction
    w = ((df["end_us"] - df["start_us"]) / WINDOW_US).clip(0, 1)
    for c in ["cpu_rate", "canonical_mem", "assigned_mem", "max_cpu"]:
        df[c] = df[c] * w
    agg = (
        df.groupby(["machine_id", "window"], as_index=False)
        .agg(cpu=("cpu_rate", "sum"), mem=("canonical_mem", "sum"),
             mem_assigned=("assigned_mem", "sum"), cpu_peak=("max_cpu", "sum"),
             tasks=("cpu_rate", "size"))
    )
    agg.to_parquet(out + ".tmp", index=False)
    os.replace(out + ".tmp", out)
    return i, len(agg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/raw/task_usage_agg")
    p.add_argument("--mod", type=int, default=64)
    p.add_argument("--parts", type=int, default=500)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for i, n in ex.map(process_part, [(i, a.mod, a.out) for i in range(a.parts)]):
            print(f"part {i}: {n}", flush=True)
    # machine capacities
    me = pd.read_csv(f"{BASE}/machine_events/part-00000-of-00001.csv.gz", header=None,
                     names=["time_us", "machine_id", "event", "platform", "cpu_cap", "mem_cap"])
    me.to_parquet(os.path.join(os.path.dirname(a.out), "machine_events.parquet"), index=False)
    print("done", file=sys.stderr)


if __name__ == "__main__":
    main()
