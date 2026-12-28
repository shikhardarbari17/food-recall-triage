import json
import shutil
from pathlib import Path

import build_site_data as b
import second_reader as sr

ROOT = Path(__file__).parent.parent
SAMPLE = ROOT / "tests/sample"


def test_site_data_matches_decisions(tmp_path):
    shutil.copytree(SAMPLE / "data", tmp_path / "data")
    assert sr.main("live", root=tmp_path) == 0  # rebuild decisions.csv with the code as it is now
    b.main(tmp_path)
    out = json.loads((tmp_path / "data/site.json").read_text())
    d = sr.read_csv(tmp_path / "data/decisions.csv").set_index("nid")
    assert len(out["recalls"]) == len(d) and (tmp_path / "data/recalls.xlsx").stat().st_size > 5000
    for r in out["recalls"]:
        assert r["bucket"] == d.loc[r["id"], "combined_bucket"] and r["url"].startswith("https://recalls-rappels.canada.ca/")
        assert r["official"] == (int(d.loc[r["id"], "official_class"][-1]) if d.loc[r["id"], "official_class"].startswith("Class") else 0)


def test_no_key_still_sends_new_recalls_to_a_person(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    shutil.copytree(SAMPLE / "data", tmp_path / "data")
    (tmp_path / "data/claude_reads.csv").write_text(",".join(sr.COLS) + "\n")
    (tmp_path / "data/decision_log.csv").unlink()
    assert sr.main("live", root=tmp_path) == 1
    assert set(sr.read_csv(tmp_path / "data/decisions.csv")["combined_bucket"]) == {"Human review"}


def test_public_page_numbers_on_the_sample(tmp_path):
    """The figures the public page works out for itself: 17 high risk = 9 caught + 7 to a person + 1 missed; lookup 31 of 40."""
    shutil.copytree(SAMPLE / "data", tmp_path / "data")
    sr.main("live", root=tmp_path)
    b.main(tmp_path)
    r = json.loads((tmp_path / "data/site.json").read_text())["recalls"]
    high = [x["bucket"] for x in r if x["official"] == 1]
    assert [high.count(k) for k in ("High risk", "Human review", "Not flagged")] == [9, 7, 1]
    assert [sum(x[k] == x["official"] for x in r) for k in ("claude", "model", "lookup")] == [31, 25, 31]
    assert sum(x["how"] == "test" for x in r) == 36
