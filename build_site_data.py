"""Prepare what the website shows: data/site.json and the Excel download data/recalls.xlsx.

Run after run_daily.py and second_reader.py:  python build_site_data.py
"""
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import xlsxwriter

import second_reader as sr
import triage

SOURCE = "https://recalls-rappels.canada.ca/sites/default/files/opendata-donneesouvertes/HCRSAMOpenData.json"
BUCKETS = [triage.HIGH, triage.REVIEW, triage.NOT_FLAGGED]


def rows(root):
    d = sr.read_csv(root / "data/decisions.csv")
    p = sr.read_csv(root / "data/predictions.csv")[["nid", "url", "p_class_1", "p_class_2", "p_class_3"]]
    d = d.merge(p, on="nid", validate="one_to_one").sort_values(["last_updated", "nid"], ascending=False)
    d["model_confidence"] = d[["p_class_1", "p_class_2", "p_class_3"]].astype(float).max(axis=1)
    return d.fillna("")


def site_json(d, root):
    past = sr.read_csv(root / "data/past_recalls.csv").set_index("nid")["official_class"]
    log = sr.read_csv(root / "data/run_log.csv")
    old = json.loads((root / "data/claude_summary.json").read_text())["results"].get("all", {})
    num = lambda c: int(c[-1]) if c in triage.CLASSES else 0
    # the free baseline: copy the official class of the closest earlier recall. 0 means there was none
    lookup = lambda r: num(past.get((r["similar_nids"].split() or [""])[0], ""))
    return {"checked_at": log["time"].iloc[-1], "recalls": [
        {"id": r["nid"], "title": r["title"], "date": r["last_updated"], "url": r["url"], "bucket": r["combined_bucket"], "why": r["why"],
         "model": num(r["model_class"]), "model_confidence": round(r["model_confidence"], 3), "claude": num(r["claude_class"]),
         "sure": r["confidence"] == "sure", "reason": r["reason"], "official": num(r["official_class"]),
         "how": r["how"], "lookup": lookup(r)} for r in d.to_dict("records")],
        "proof": {k: old.get(k) for k in ("graded", "class_1", "model_alone", "claude_alone", "combined")}}


def excel(d, path, as_of):
    wb = xlsxwriter.Workbook(str(path))
    font = {"font_name": "Arial", "font_size": 10}
    plain, bold = wb.add_format(font), wb.add_format({**font, "bold": True})
    raw = wb.add_format({**font, "font_color": "#00008B", "valign": "top", "text_wrap": True})
    raw_date = wb.add_format({**font, "font_color": "#00008B", "valign": "top", "num_format": "yyyy-mm-dd"})
    raw_pct = wb.add_format({**font, "font_color": "#00008B", "valign": "top", "num_format": "0%"})
    head = wb.add_format({**font, "bold": True, "bottom": 1, "text_wrap": True, "bg_color": "#E6EBED"})
    link = wb.add_format({**font, "font_color": "#0563C1", "underline": 1})
    s, w = wb.add_worksheet("Summary"), wb.add_worksheet("Recalls")

    def top(ws, what, note):
        for i, (a, b) in enumerate([("Source", "Government of Canada recalls and safety alerts, food recalls"), ("Link", SOURCE), ("What this sheet has", what), ("Note", note)]):
            ws.write(i, 0, a, bold)
            ws.write_url(i, 1, b, link) if a == "Link" else ws.write(i, 1, b, plain)

    top(w, "One row per recall. Title, date and official class are copied from the source. The rest is what the model and Claude said.",
        "Class 1 is high risk, Class 2 is moderate risk, Class 3 is low or no risk. A blank official class means not published yet.")
    cols = [("Recall ID", "nid", 11), ("Date", "last_updated", 12), ("Title", "title", 60), ("Result", "combined_bucket", 15), ("Why", "why", 24),
            ("Model class", "model_class", 12), ("Model confidence", "model_confidence", 12), ("Claude class", "claude_class", 12),
            ("Claude sure?", "confidence", 12), ("Claude's reason", "reason", 70), ("Official class", "official_class", 12), ("Government page", "url", 40)]
    for c, (name, key, width) in enumerate(cols):
        w.write(5, c, name, head)
        w.set_column(c, c, width)
        for i, v in enumerate(d[key]):
            if key == "last_updated":
                w.write_datetime(6 + i, c, datetime.fromisoformat(v), raw_date)
            elif key == "model_confidence":
                w.write_number(6 + i, c, v, raw_pct)
            elif key == "url":
                w.write_url(6 + i, c, v, link)
            else:
                w.write_string(6 + i, c, v, raw)
    last = 6 + len(d)
    w.freeze_panes(6, 0)
    w.autofilter(5, 0, max(last - 1, 5), len(cols) - 1)

    top(s, "Counts by result. Every number is a formula that reads the Recalls sheet.", "Change the date in B6 to move the 7 and 30 day windows.")
    s.write(5, 0, "Up to date", bold)
    s.write_datetime(5, 1, datetime.combine(as_of, datetime.min.time()), raw_date)
    s.set_column(0, 0, 22)
    s.set_column(1, 12, 15)
    R = lambda c: f"Recalls!${c}$7:${c}${max(last, 7)}"
    row = 7
    for label, days in (("Last 7 days", 7), ("Last 30 days", 30), ("All recalls read by Claude", None)):
        for c, h in enumerate([label, "Recalls", "Officially high risk", "Officially not high risk", "No official class yet"]):
            s.write(row, c, h, head)
        g = d if days is None else d[(d["last_updated"] >= (as_of - timedelta(days=days)).isoformat()) & (d["last_updated"] <= as_of.isoformat())]
        win = "" if days is None else f',{R("B")},">="&$B$6-{days},{R("B")},"<="&$B$6'
        for i, b in enumerate(BUCKETS, 1):
            o = g.loc[g["combined_bucket"] == b, "official_class"]
            base, x = f'{R("D")},$A{row + i + 1}{win}', row + i + 1
            s.write(row + i, 0, b, plain)
            s.write_formula(row + i, 1, f"=COUNTIFS({base})", plain, len(o))
            s.write_formula(row + i, 2, f'=COUNTIFS({base},{R("K")},"Class 1")', plain, int((o == "Class 1").sum()))
            s.write_formula(row + i, 3, f'=COUNTIFS({base},{R("K")},"Class 2")+COUNTIFS({base},{R("K")},"Class 3")', plain, int(o.isin(["Class 2", "Class 3"]).sum()))
            s.write_formula(row + i, 4, f"=B{x}-C{x}-D{x}", plain, int((~o.isin(triage.CLASSES)).sum()))
        row += 5
    wb.close()


def main(root="."):
    root = Path(root)
    d = rows(root)
    out = site_json(d, root)
    (root / "data/site.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    as_of = datetime.fromisoformat(out["checked_at"].replace("Z", "+00:00")).astimezone(ZoneInfo("America/Toronto")).date()
    excel(d, root / "data/recalls.xlsx", as_of)
    print(f"Website data ready: {len(d)} recalls")


if __name__ == "__main__":
    main()
