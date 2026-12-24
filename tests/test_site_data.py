import json
import shutil
from pathlib import Path

import build_site_data as b
import second_reader as sr

ROOT = Path(__file__).parent.parent


def test_site_data_matches_decisions(tmp_path):
    shutil.copytree(ROOT / "data", tmp_path / "data")
    b.main(tmp_path)
    out = json.loads((tmp_path / "data/site.json").read_text())
    d = sr.read_csv(tmp_path / "data/decisions.csv").set_index("nid")
    assert len(out["recalls"]) == len(d) and (tmp_path / "data/recalls.xlsx").stat().st_size > 5000
    for r in out["recalls"]:
        assert r["bucket"] == d.loc[r["id"], "combined_bucket"] and r["url"].startswith("https://recalls-rappels.canada.ca/")
        assert r["official"] == (int(d.loc[r["id"], "official_class"][-1]) if d.loc[r["id"], "official_class"].startswith("Class") else 0)


def test_no_key_still_sends_new_recalls_to_a_person(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    shutil.copytree(ROOT / "data", tmp_path / "data")
    (tmp_path / "data/claude_reads.csv").write_text(",".join(sr.COLS) + "\n")
    assert sr.main("live", root=tmp_path) == 1
    assert set(sr.read_csv(tmp_path / "data/decisions.csv")["combined_bucket"]) == {"Human review"}
