import os

DB_URL = os.getenv("DATABASE_URL", "postgresql://capml:capml@localhost:5432/capml")
DATA_DIR = os.getenv("DATA_DIR", "data")
# The trace uses offsets in microseconds; anchor them to a fixed date for readability.
TRACE_EPOCH = "2011-05-01 00:00:00+00:00"
FORECAST_HORIZON_H = 24          # evaluation horizon (hours)
CAPACITY_HORIZON_D = 7           # how far ahead capacity advice looks (29 days of history -> keep it short)
CPU_THRESHOLD = 0.80             # scale-up threshold on p95 CPU utilisation
RIGHTSIZE_P95 = 0.25             # below this p95 CPU -> rightsizing candidate
