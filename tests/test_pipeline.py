"""Checks for the awkward cases. Uses the saved model and made-up recalls. No network needed."""
import copy
import json
import shutil
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "tests/sample"
sys.path.insert(0, str(ROOT))
import run_daily  # noqa: E402
import triage  # noqa: E402
from download_feed import FIELDS, FeedProblem, check  # noqa: E402

CARD = json.loads((ROOT / "models/v0.json").read_text())
MODEL = joblib.load(ROOT / "models/v0.joblib")
NOW = "2027-01-01T00:00:00Z"


def recall(nid, title, issue, cls="", category="Dairy"):
    return {**{f: "" for f in FIELDS}, "NID": nid, "Title": title, "Issue": issue, "Category": category,
            "Organization": "CFIA", "Recall class": cls, "Last updated": "2027-01-01", "URL": "https://example.test"}


BASE = [recall("1", "Test cheese recalled due to Listeria monocytogenes", "Listeria", "Class 1"),
        recall("2", "Test beef recalled due to spoilage", "Non harmful (quality or spoilage)", "", "Meat and poultry")]


def start():
    known = pd.DataFrame([{"nid": r["NID"], "fingerprint": triage.fingerprint(r), "official_class": r["Recall class"]} for r in BASE])
    preds, *_ = run_daily.compare(BASE, known.iloc[0:0], pd.DataFrame(columns=pd.read_csv(SAMPLE / "data/predictions.csv", nrows=0).columns), MODEL, CARD, NOW)
    return known, preds


def go(food, known, preds):
    return run_daily.compare(food, known, preds, MODEL, CARD, "2027-01-02T00:00:00Z")


def test_clear_cases_land_in_the_right_buckets():
    _, p = start()
    assert list(p["bucket"]) == [triage.HIGH, triage.NOT_FLAGGED]
    assert list(p["outcome"]) == ["Right", "Waiting for class"]


def test_same_file_changes_nothing():
    known, p = start()
    p2, _, events, new, *_ = go(BASE, known, p)
    assert not events and not new and p2.equals(p)


def test_only_the_new_recall_is_scored():
    known, p = start()
    p2, k2, _, new, *_ = go(BASE + [recall("3", "Test snack recalled due to undeclared milk", "Milk", "Class 2")], known, p)
    assert [r["NID"] for r in new] == ["3"] and len(p2) == 3 and len(k2) == 3
    assert p2.iloc[:2].equals(p)


def test_late_class_grades_the_locked_prediction():
    known, p = start()
    food = copy.deepcopy(BASE)
    food[1]["Recall class"] = "Class 1"
    p2, _, events, *_ = go(food, known, p)
    assert p2.loc[1, "outcome"] == "Missed high risk"
    assert p2.loc[1, "p_class_1"] == p.loc[1, "p_class_1"] and p2.loc[1, "scored_at"] == NOW
    assert events[0][2] == "official class changed"


def test_edited_wording_does_not_rescore():
    known, p = start()
    food = copy.deepcopy(BASE)
    food[1]["Title"] = "Test beef recalled due to Listeria monocytogenes"
    p2, _, events, _, _, edits, _ = go(food, known, p)
    assert edits == 1 and p2.equals(p) and events[0][2] == "wording edited"


def test_removed_recall_is_not_scored_again_when_it_returns():
    known, p = start()
    p2, k2, events, *_ = go(BASE[:1], known, p)
    assert events[0][2] == "removed from file" and len(p2) == 2
    p3, _, _, new, *_ = go(BASE, k2, p2)
    assert not new and len(p3) == 2


def test_flood_of_new_recalls_stops_the_run():
    known, p = start()
    with pytest.raises(FeedProblem):
        go(BASE + [recall(f"n{i}", "x", "Milk") for i in range(101)], known, p)


def test_answer_and_advice_never_change_the_score():
    a = recall("9", "Test snack recalled due to undeclared milk", "Milk", "Class 1")
    b = {**a, "Recall class": "Class 3", "What you should do": "Do not eat it. Call your doctor."}
    pa, pb = MODEL.predict_proba(triage.features([a, b]))
    assert (pa == pb).all()


@pytest.mark.parametrize("raw", [b"<html>down</html>", b"[]", b'{"a": 1}'])
def test_bad_files_are_refused(raw):
    with pytest.raises(FeedProblem):
        check(raw)


def test_changed_layout_is_refused():
    rows = [{**recall(str(i), "t", "Milk")} for i in range(30000)]
    del rows[5]["Issue"]
    with pytest.raises(FeedProblem):
        check(json.dumps(rows).encode())


def test_failed_download_saves_nothing(tmp_path, monkeypatch):
    for d in ("data", "models"):
        shutil.copytree((SAMPLE if d == "data" else ROOT) / d, tmp_path / d)
    before = {f.name: f.read_bytes() for f in (tmp_path / "data").iterdir()}
    monkeypatch.setattr(run_daily, "download", lambda *a: (b"broken", {"etag": "x", "file_time": ""}))
    with pytest.raises(FeedProblem):
        run_daily.main(tmp_path)
    assert before == {f.name: f.read_bytes() for f in (tmp_path / "data").iterdir()}


def test_unchanged_file_is_logged_and_scores_nothing(tmp_path, monkeypatch):
    for d in ("data", "models"):
        shutil.copytree((SAMPLE if d == "data" else ROOT) / d, tmp_path / d)
    before = (tmp_path / "data/predictions.csv").read_bytes()
    monkeypatch.setattr(run_daily, "download", lambda *a: (None, {"etag": "x", "file_time": "t"}))
    run_daily.main(tmp_path)
    assert (tmp_path / "data/predictions.csv").read_bytes() == before
    assert pd.read_csv(tmp_path / "data/run_log.csv").iloc[-1]["result"] == "Nothing new"


def test_outdated_copy_is_ignored(tmp_path, monkeypatch):
    """Seen for real on 2026-12-24: the server returned the previous day's file after the new one."""
    for d in ("data", "models"):
        shutil.copytree((SAMPLE if d == "data" else ROOT) / d, tmp_path / d)
    state = json.loads((tmp_path / "data/state.json").read_text())
    state["file_time"] = "Thu, 24 Dec 2026 02:21:27 GMT"
    (tmp_path / "data/state.json").write_text(json.dumps(state))
    before = {n: (tmp_path / "data" / n).read_bytes() for n in ("predictions.csv", "known_recalls.csv", "state.json")}
    monkeypatch.setattr(run_daily, "download", lambda *a: (b"old copy", {"etag": "old", "file_time": "Wed, 23 Dec 2026 02:27:09 GMT"}))
    run_daily.main(tmp_path)
    assert before == {n: (tmp_path / "data" / n).read_bytes() for n in before}
    assert pd.read_csv(tmp_path / "data/run_log.csv").iloc[-1]["result"] == "Outdated copy ignored"


def test_date_change_is_logged_and_does_not_rescore():
    """Seen for real: recall 83051 was updated on 2026-12-24 and nothing was logged."""
    known, p = start()
    known["last_updated"] = [r["Last updated"] for r in BASE]
    food = copy.deepcopy(BASE)
    food[0]["Last updated"] = "2027-01-09"
    p2, k2, events, *_ = go(food, known, p)
    assert events[0][2:] == (run_daily.DATE_CHANGED, "2027-01-01", "2027-01-09") and p2.equals(p)
    assert k2.loc[0, "last_updated"] == "2027-01-09"


def test_every_request_has_a_unique_address_and_an_old_copy_is_asked_again(monkeypatch):
    import download_feed as df
    seen, copies = [], ["Wed, 23 Dec 2026 02:27:09 GMT", "Fri, 25 Dec 2026 02:12:27 GMT"]

    class Reply:
        def __init__(self, t): self.headers = {"ETag": t, "Last-Modified": t}
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b"file"

    def fake(req, timeout):
        seen.append(req.full_url)
        return Reply(copies[len(seen) - 1])

    monkeypatch.setattr(df.urllib.request, "urlopen", fake)
    raw, info = df.download("x", "Thu, 24 Dec 2026 02:21:27 GMT")
    assert info["file_time"] == copies[1] and len(set(seen)) == 2 and all("?t=" in u for u in seen)


def test_new_model_version_never_touches_live_files(tmp_path, monkeypatch):
    import build_version as bv
    for d in ("data", "models"):
        shutil.copytree((SAMPLE if d == "data" else ROOT) / d, tmp_path / d)
    before = {f: f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()}
    monkeypatch.chdir(tmp_path)
    many = [recall(str(i), f"Food {i} recalled due to undeclared {a}", a, c) for i in range(60) for a, c in (("Milk", "Class 1"), ("Soy", "Class 2"), ("Mould", "Class 3"))]
    for i, r in enumerate(many):
        r["NID"], r["Last updated"] = str(i), f"{2020 + i % 7}-0{1 + i % 9}-15"
    monkeypatch.setattr(bv, "check", lambda raw: (many, "sha"))
    (tmp_path / "f.json").write_text("x")
    bv.main("v9", "f.json")
    assert all(f.read_bytes() == b for f, b in before.items()) and (tmp_path / "data/replays/v9.csv").exists()
    with pytest.raises(SystemExit):
        bv.main("v0", "f.json")
