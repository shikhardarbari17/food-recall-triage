"""Check the government file and score only what is new.

- No change in the file, or an outdated copy of it: log the check and stop.
- New recall: score it once with the current model. That prediction is locked.
- Official class added or changed: regrade the locked prediction and log the change.
- Wording or date edited: log it. The prediction stays.
Nothing is saved unless the whole run succeeds.
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

import triage
from build_version import prediction
from download_feed import FeedProblem, check, download, older

MAX_NEW = 100  # a normal day brings 0 to 5, so more than this means something is wrong
DATE_CHANGED = "government updated the recall"
EVENT_COLS = ["time", "nid", "event", "before", "after"]
LOG_COLS = ["time", "trigger", "result", "file_time", "food_records", "new_recalls", "class_changes", "text_edits", "removed",
            "date_changes", "run_id"]


def read(path, cols=None):
    if Path(path).exists():
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    return pd.DataFrame(columns=cols)


def is_older(new_time, last_time):
    """The government's servers sometimes hand out yesterday's copy after today's. Never go backwards."""
    return older(new_time, last_time)


def compare(food, known, preds, model, card, now):
    """Pure step: work out what changed. Returns new tables and writes nothing."""
    old = known.set_index("nid").to_dict("index")
    ids = {r["NID"] for r in food}
    new = [r for r in food if r["NID"] not in old]
    if len(new) > MAX_NEW:
        raise FeedProblem(f"{len(new)} new recalls in one run is not normal, so nothing was scored")
    removed = [n for n in old if n not in ids]
    if len(removed) > MAX_NEW:
        raise FeedProblem(f"{len(removed)} recalls disappeared from the file, so nothing was changed")
    events, classes, edits = [], {}, 0
    for r in food:
        was = old.get(r["NID"])
        if not was:
            continue
        cls = r["Recall class"].strip()
        if cls != was["official_class"]:
            events.append((now, r["NID"], "official class changed", was["official_class"], cls))
            classes[r["NID"]] = cls
        if triage.fingerprint(r) != was["fingerprint"]:
            events.append((now, r["NID"], "wording edited", was["fingerprint"], triage.fingerprint(r)))
            edits += 1
        if was.get("last_updated") and r["Last updated"] != was["last_updated"]:
            events.append((now, r["NID"], DATE_CHANGED, was["last_updated"], r["Last updated"]))
    events += [(now, n, "removed from file", old[n]["official_class"], "") for n in removed]
    preds = preds.copy()
    for n, cls in classes.items():
        hit = preds["nid"] == n
        preds.loc[hit, "official_class"] = cls
        preds.loc[hit, "outcome"] = [triage.outcome(b, cls) for b in preds.loc[hit, "bucket"]]
    if new:
        probs = model.predict_proba(triage.features(new))
        rows = [prediction(r, p, card["cut_low"], card["cut_high"], "live", card["version"], now) for r, p in zip(new, probs)]
        preds = pd.concat([preds, pd.DataFrame(rows).astype(str)], ignore_index=True)
    # Removed recalls stay known, so one that comes back is not scored twice.
    keep = known[known["nid"].isin(removed)]
    table = pd.DataFrame([{"nid": r["NID"], "fingerprint": triage.fingerprint(r), "official_class": r["Recall class"].strip(),
                           "last_updated": r["Last updated"]} for r in food])
    return preds, pd.concat([table, keep], ignore_index=True).fillna(""), events, new, classes, edits, removed


def main(root="."):
    root = Path(root)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    state = json.loads((root / "data/state.json").read_text())
    version = (root / "models/current.txt").read_text().strip()
    card = json.loads((root / f"models/{version}.json").read_text())
    log = {"time": now, "trigger": os.environ.get("GITHUB_EVENT_NAME", "local"), "new_recalls": 0, "class_changes": 0,
           "text_edits": 0, "removed": 0, "date_changes": 0, "food_records": state["food_records"],
           "run_id": os.environ.get("GITHUB_RUN_ID", "")}
    raw, info = download(state["etag"], state["file_time"])
    preds = read(root / "data/predictions.csv")
    if raw is None:
        log.update(result="Nothing new", file_time=info["file_time"] or state["file_time"])
    elif is_older(info["file_time"], state["file_time"]):
        log.update(result="Outdated copy ignored", file_time=state["file_time"])
    else:
        food, sha = check(raw)
        known = read(root / "data/known_recalls.csv")
        model = joblib.load(root / f"models/{version}.joblib")
        preds, known, events, new, classes, edits, removed = compare(food, known, preds, model, card, now)
        log.update(result="Updated" if new or events else "Nothing new for food", file_time=info["file_time"],
                   food_records=len(food), new_recalls=len(new), class_changes=len(classes), text_edits=edits, removed=len(removed),
                   date_changes=sum(e[2] == DATE_CHANGED for e in events))
        if events:
            old = read(root / "data/events.csv", EVENT_COLS)
            pd.concat([old, pd.DataFrame(events, columns=EVENT_COLS)]).to_csv(root / "data/events.csv", index=False)
        preds.to_csv(root / "data/predictions.csv", index=False)
        known.to_csv(root / "data/known_recalls.csv", index=False)
        triage.past_table(food).to_csv(root / "data/past_recalls.csv", index=False)
        state = {"etag": info["etag"], "file_time": info["file_time"], "sha256": sha, "food_records": len(food)}
        (root / "data/state.json").write_text(json.dumps(state, indent=2) + "\n")
        for r in preds.tail(len(new)).to_dict("records") if new else []:
            print(f"NEW  {r['bucket']:12s} {float(r['p_class_1']):.0%} high risk | official {r['official_class'] or 'none yet'} | {r['outcome']} | {r['title']}")
    live = preds[preds["source"] == "live"]
    summary = {"last_checked": now, "last_result": log["result"], "government_file_time": log["file_time"], "model_version": version,
               "replay": triage.summarize(preds[preds["source"] == "replay"]), "live": triage.summarize(live)}
    (root / "data/summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    runs = read(root / "data/run_log.csv", LOG_COLS)
    pd.concat([runs, pd.DataFrame([log])[LOG_COLS]]).to_csv(root / "data/run_log.csv", index=False)
    print(json.dumps(log))


if __name__ == "__main__":
    try:
        main()
    except FeedProblem as e:
        print("STOPPED, last good results kept:", e)
        sys.exit(1)
