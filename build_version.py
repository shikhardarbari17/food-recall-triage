"""Build a model version and replay history blind to see how it does.

Usage: python build_version.py v0 path/to/HCRSAMOpenData.json
Every past quarter is scored by a model trained only on earlier quarters, with cut-offs set on
the eight quarters before it. The final model then learns from everything up to the snapshot.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

import triage
from download_feed import check

START_SCORING, START_BUCKETS = pd.Period("2021Q1"), pd.Period("2023Q1")


def replay(food):
    d = pd.DataFrame(food)
    d["y"], d["date"] = d["Recall class"].map(triage.CLASSES), pd.to_datetime(d["Last updated"], errors="coerce")
    d = d[d.y.notna() & (d.date >= triage.TRAIN_FROM)].sort_values("date", kind="stable").reset_index(drop=True)
    d["y"] = d.y.astype(int)
    x, q = triage.features(d.to_dict("records")), d.date.dt.to_period("Q")
    test = q >= START_SCORING
    p = np.full((len(d), 3), np.nan)
    for k in sorted(q[test].unique()):
        past, now = q < k, q == k
        p[now.values] = triage.fit(x[past], d.y[past], d.date[past]).predict_proba(x[now])
    rows = []
    for k in sorted(q[q >= START_BUCKETS].unique()):
        h = ((q < k) & (q >= k - triage.LOOKBACK_QUARTERS)).values
        low, high = triage.cutoffs(p[h, 0], d.y.values[h])
        for i in np.flatnonzero((q == k).values):
            rows.append((i, low, high))
    recent = (q > q.max() - triage.LOOKBACK_QUARTERS).values
    final_cuts = triage.cutoffs(p[recent, 0], d.y.values[recent])
    return d, x, p, rows, final_cuts


def prediction(r, probs, low, high, source, version, when):
    b = triage.bucket(probs[0], low, high)
    return {"nid": r["NID"], "title": " ".join(r["Title"].split()), "issue": r["Issue"], "category": r["Category"],
            "url": r["URL"], "last_updated": r["Last updated"], "source": source, "model_version": version,
            "p_class_1": round(float(probs[0]), 4), "p_class_2": round(float(probs[1]), 4),
            "p_class_3": round(float(probs[2]), 4), "predicted_class": f"Class {int(np.argmax(probs)) + 1}",
            "cut_low": low, "cut_high": high, "bucket": b, "scored_at": when,
            "official_class": r["Recall class"].strip(), "outcome": triage.outcome(b, r["Recall class"].strip())}


def main(version, path):
    raw = Path(path).read_bytes()
    food, sha = check(raw)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    d, x, p, rows, (low, high) = replay(food)
    records = d.to_dict("records")
    preds = pd.DataFrame([prediction(records[i], p[i], lo, hi, "replay", version, now) for i, lo, hi in rows])
    Path("models").mkdir(exist_ok=True)
    Path("data").mkdir(exist_ok=True)
    joblib.dump(triage.fit(x, d.y, d.date), f"models/{version}.joblib", compress=3)
    card = {"version": version, "built_at": now, "status": "current", "method": "logistic regression on title, product, issue, category",
            "trained_on": len(d), "trained_from": str(d.date.min().date()), "trained_to": str(d.date.max().date()),
            "cut_low": low, "cut_high": high, "snapshot_sha256": sha, "scikit_learn": sklearn.__version__,
            "replay": triage.summarize(preds)}
    Path(f"models/{version}.json").write_text(json.dumps(card, indent=2) + "\n")
    Path("models/current.txt").write_text(version + "\n")
    preds.to_csv("data/predictions.csv", index=False)
    pd.DataFrame([{"nid": r["NID"], "fingerprint": triage.fingerprint(r), "official_class": r["Recall class"].strip()}
                  for r in food]).to_csv("data/known_recalls.csv", index=False)
    triage.past_table(food).to_csv("data/past_recalls.csv", index=False)
    Path("data/state.json").write_text(json.dumps({"etag": "", "file_time": "", "sha256": sha, "food_records": len(food)}, indent=2) + "\n")
    print(json.dumps(card, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:3])
