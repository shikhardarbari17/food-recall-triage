"""Write a stopped run in data/run_log.csv. Uses only what comes with Python, so it works when an install fails.

  python log_failure.py "why it stopped"
"""
import csv
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


def main(why, path="data/run_log.csv"):
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as f:
        cols = next(csv.reader(f))
    row = {"time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "trigger": os.environ.get("GITHUB_EVENT_NAME", "local"),
           "result": f"STOPPED: {why}", "run_id": os.environ.get("GITHUB_RUN_ID", "")}
    with path.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerow([row.get(c, "") for c in cols])
    print(row["result"])


if __name__ == "__main__":
    main(sys.argv[1])
