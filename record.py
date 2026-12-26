"""The locked record of decisions: data/decision_log.csv.

One row per recall, written once, on the day it was decided. Rows are only ever added.
If a rule, model or prompt changes later, old rows stay as they are, and the new version's
answers on old recalls are shown apart as a "what if" (see second_reader.py).

  python record.py verify    compare the files with the last saved version and stop if an old row changed
"""
import io
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

LOG = "data/decision_log.csv"
COLS = ["nid", "kind", "how", "decided_at", "rule_version", "model_version", "prompt_version", "claude_model", "model_class",
        "model_confidence", "p_class_1", "claude_class", "claude_confidence", "bucket", "why", "official_class_then", "saved_from"]
# file -> (what names a row, columns that may change later). None means nothing may change.
LOCKED = {
    LOG: (["nid"], []),
    "data/claude_reads.csv": (["nid", "prompt_version"], []),
    "data/predictions.csv": (["nid"], ["official_class", "outcome"]),
    "data/run_log.csv": (["time"], []),
    "data/events.csv": (["time", "nid", "event"], []),
}


class RecordChanged(Exception):
    """An old row was changed or removed. Nothing may be saved."""


def read(root="."):
    path = Path(root) / LOG
    return pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else pd.DataFrame(columns=COLS)


def append(root, rows):
    """Add decisions. A recall that already has one is refused."""
    if not rows:
        return
    ids = [r["nid"] for r in rows]
    again = set(ids) & set(read(root)["nid"])
    if again or len(set(ids)) != len(ids):
        raise RecordChanged(f"already decided: {sorted(again) or ids}")
    path = Path(root) / LOG
    pd.DataFrame(rows, columns=COLS).astype(str).to_csv(path, mode="a", header=not path.exists(), index=False)


def how(kind):
    """Did it run by itself, or did someone start it?"""
    if kind == "test":
        return "test"
    return "by itself" if os.environ.get("GITHUB_EVENT_NAME") == "schedule" else "by hand"


def stamp():
    run = os.environ.get("GITHUB_RUN_ID")
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), f"run {run}" if run else "local"


def compare(name, old, new, key, may_change):
    """Raise if any old row is missing, moved or different."""
    if new is None:
        raise RecordChanged(f"{name} was removed")
    lost = [c for c in old.columns if c not in new.columns]
    if lost:
        raise RecordChanged(f"{name} lost columns {lost}")
    if len(new) < len(old):
        raise RecordChanged(f"{name} went from {len(old)} rows to {len(new)}")
    if new.duplicated(key).any():
        raise RecordChanged(f"{name} has the same record twice")
    cols = [c for c in old.columns if c not in may_change]
    diff = (old[cols].reset_index(drop=True) != new[cols].iloc[:len(old)].reset_index(drop=True)).any(axis=1)
    if diff.any():
        raise RecordChanged(f"{name}: {int(diff.sum())} old rows changed, first is {old.loc[diff.idxmax(), key].to_dict()}")


def verify(root=".", ref="HEAD"):
    """Compare every locked file with the version last saved in git."""
    root, seen = Path(root), 0
    load = lambda f: pd.read_csv(f, dtype=str, keep_default_na=False)
    for name, (key, may_change) in LOCKED.items():
        old = subprocess.run(["git", "-C", str(root), "show", f"{ref}:{name}"], capture_output=True)
        if old.returncode:
            continue  # not saved before
        old = load(io.BytesIO(old.stdout))
        compare(name, old, load(root / name) if (root / name).exists() else None, key, may_change)
        seen += len(old)
    if not seen:
        raise RecordChanged("found nothing to compare with, so the check proves nothing")
    print(f"Record check passed: {seen} old rows unchanged")


if __name__ == "__main__":
    try:
        verify()
    except RecordChanged as e:
        print("STOPPED, the old record would change:", e)
        sys.exit(1)
