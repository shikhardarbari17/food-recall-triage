"""The old record must never change, whatever happens to the rule, the prompt, the model or Claude."""
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "tests/sample"
sys.path.insert(0, str(ROOT))
import log_failure  # noqa: E402
import record  # noqa: E402
import second_reader as sr  # noqa: E402
from tests.test_second_reader import Fake  # noqa: E402


@pytest.fixture
def root(tmp_path):
    shutil.copytree(SAMPLE / "data", tmp_path / "data")
    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)
    git("init"), git("add", "."), git("commit", "-m", "x")
    return tmp_path


def log(root):
    return (root / record.LOG).read_bytes()


def test_new_prompt_keeps_every_old_decision_and_asks_nothing_again(root, monkeypatch):
    before, c = log(root), Fake()
    monkeypatch.setattr(sr, "PROMPT_VERSION", "p9")
    assert sr.main("live", c, root) == 0
    assert log(root) == before and len(c.sent) == 0
    assert len(sr.read_csv(root / "data/decisions.csv")) == 40


def test_new_rule_keeps_every_old_decision(root, monkeypatch):
    before = log(root)
    monkeypatch.setattr(sr, "decide", lambda *a: "Human review")
    sr.main("live", Fake(), root)
    d = sr.read_csv(root / "data/decisions.csv")
    assert log(root) == before and set(d["combined_bucket"]) == {"Human review", "High risk", "Not flagged"}


def test_decision_made_while_claude_was_down_is_kept(root):
    p = root / record.LOG
    lines = p.read_text().splitlines(keepends=True)
    p.write_text("".join(x for x in lines if not x.startswith("83184,")))
    reads = sr.read_csv(root / sr.READS)
    reads[reads["nid"] != "83184"].to_csv(root / sr.READS, index=False)
    assert sr.main("live", Fake(fail=True), root) == 1
    down = log(root)
    assert sr.main("live", Fake(), root) == 0  # Claude is back and reads it
    d = sr.read_csv(root / "data/decisions.csv").set_index("nid")
    assert log(root) == down and d.loc["83184", "combined_bucket"] == "Human review" and "83184" in set(sr.read_csv(root / sr.READS)["nid"])


def test_a_recall_cannot_be_decided_twice(root):
    with pytest.raises(record.RecordChanged):
        record.append(root, [record.read(root).iloc[0].to_dict()])


def test_verify_passes_when_rows_are_added_and_official_class_moves(root):
    p = sr.read_csv(root / "data/predictions.csv")
    p.loc[5, ["official_class", "outcome"]] = ["Class 3", "Right"]
    p.to_csv(root / "data/predictions.csv", index=False)
    log_failure.main("test", root / "data/run_log.csv")
    record.verify(root)


@pytest.mark.parametrize("name,col", [("decision_log", "bucket"), ("claude_reads", "claude_class"), ("predictions", "p_class_1"), ("run_log", "result"), ("events", "before")])
def test_verify_stops_on_a_changed_or_missing_old_row(root, name, col):
    f = root / f"data/{name}.csv"
    good = sr.read_csv(f)
    bad = good.copy()
    bad.loc[0, col] = "changed"
    bad.to_csv(f, index=False)
    with pytest.raises(record.RecordChanged):
        record.verify(root)
    good.iloc[1:].to_csv(f, index=False)
    with pytest.raises(record.RecordChanged):
        record.verify(root)


def test_stopped_run_is_logged(root):
    f = root / "data/run_log.csv"
    log_failure.main("government file, or scoring", f)
    last = list(csv.DictReader(f.open()))[-1]
    assert last["result"] == "STOPPED: government file, or scoring" and last["time"]
