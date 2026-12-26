"""Checks for the Claude step. Uses a stand-in for Claude, so no key and no cost."""
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "tests/sample"
sys.path.insert(0, str(ROOT))
import second_reader as sr  # noqa: E402


class Fake:
    def __init__(self, cls="Class 1", conf="sure", stop="end_turn", fail=False):
        self.sent, self.messages = [], self
        self.answer, self.stop, self.fail = {"reason": "x", "official_class": cls, "confidence": conf}, stop, fail

    def create(self, **k):
        self.sent.append(k)
        if self.fail:
            raise RuntimeError("down")
        return NS(stop_reason=self.stop, content=[NS(type="thinking"), NS(type="text", text=json.dumps(self.answer))],
                  usage=NS(input_tokens=1000, output_tokens=100))


def setup(tmp_path):
    shutil.copytree(SAMPLE / "data", tmp_path / "data")
    for f in ("claude_reads.csv", "claude_summary.json", "decisions.csv", "decision_log.csv"):
        (tmp_path / "data" / f).unlink(missing_ok=True)
    return tmp_path


def test_model_predictions_are_never_touched_and_each_recall_is_read_once(tmp_path):
    root = setup(tmp_path)
    before = (root / "data/predictions.csv").read_bytes()
    c = Fake()
    assert sr.main("test", c, root) == 0
    n = len(c.sent)
    assert n > 0 and (root / "data/predictions.csv").read_bytes() == before
    sr.main("test", c, root)
    assert len(c.sent) == n


def test_the_answer_is_never_in_the_question():
    past, preds = sr.read_csv(SAMPLE / "data/past_recalls.csv"), sr.read_csv(SAMPLE / "data/predictions.csv")
    r = preds[preds["bucket"] == "Human review"].iloc[-3].to_dict()
    a = sr.question({**r, "official_class": "Class 1", "outcome": "x"}, sr.similar(r, past))
    b = sr.question({**r, "official_class": "Class 3", "outcome": "y"}, sr.similar(r, past))
    assert a == b


def test_similar_cases_are_always_earlier_and_never_itself():
    past, preds = sr.read_csv(SAMPLE / "data/past_recalls.csv"), sr.read_csv(SAMPLE / "data/predictions.csv")
    for r in preds[preds["bucket"] == "Human review"].tail(40).to_dict("records"):
        s = sr.similar(r, past)
        assert len(s) == sr.SIMILAR and (s["last_updated"] < r["last_updated"]).all() and r["nid"] not in set(s["nid"])


def test_only_recalls_after_training_data_are_tested():
    preds = sr.read_csv(SAMPLE / "data/predictions.csv")
    assert (sr.choose(preds, pd.DataFrame(columns=sr.COLS), "test")["last_updated"] >= sr.KNOWLEDGE_ENDS).all()


def test_failure_saves_nothing_wrong(tmp_path):
    root = setup(tmp_path)
    assert sr.main("test", Fake(fail=True), root) == 1
    assert len(sr.read_csv(root / sr.READS)) == 0
    assert sr.main("test", Fake(stop="refusal"), root) == 1
    assert len(sr.read_csv(root / sr.READS)) == 0


def test_combined_rule():
    assert sr.decide("Class 1", "Class 1", "sure", 0.9) == "High risk"
    assert sr.decide("Class 2", "Class 2", "sure", 0.9) == "Not flagged"
    assert sr.decide("Class 1", "Class 1", "not sure", 0.9) == "Human review"
    assert sr.decide("Class 2", "Class 1", "sure", 0.9) == "Human review"
    assert sr.decide("Class 2", "Class 3", "sure", 0.9) == "Human review"


def test_claude_is_not_shown_the_models_opinion():
    past, preds = sr.read_csv(SAMPLE / "data/past_recalls.csv"), sr.read_csv(SAMPLE / "data/predictions.csv")
    r = preds.iloc[-3].to_dict()
    a = sr.question(r, sr.similar(r, past))
    b = sr.question({**r, "p_class_1": "0.99", "predicted_class": "Class 3", "bucket": "x"}, sr.similar(r, past))
    assert a == b


def test_unread_live_recall_goes_to_a_person(tmp_path):
    root = setup(tmp_path)
    assert sr.main("live", Fake(fail=True), root) == 1
    d = sr.read_csv(root / "data/decisions.csv")
    assert len(d) > 0 and set(d["combined_bucket"]) == {"Human review"} and set(d["why"]) == {"Claude has not read it yet"}


def test_model_must_be_confident_enough_to_agree():
    assert sr.decide("Class 1", "Class 1", "sure", 0.44) == "Human review"
    assert sr.decide("Class 1", "Class 1", "sure", 0.45) == "High risk"
    assert sr.decide("Class 3", "Class 3", "sure", 0.59) == "Human review"
    assert sr.decide("Class 3", "Class 3", "sure", 0.60) == "Not flagged"
