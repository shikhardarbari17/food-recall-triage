# Food Recall Triage

A risk triage system for Canadian food recalls. It predicts how the Canadian Food Inspection Agency (CFIA) will classify a recall, then grades itself against the official class.

**Not for safety decisions.** For real recall information, use the official [Recalls and Safety Alerts](https://recalls-rappels.canada.ca/en) site.

**Status:** version 0 scores recalls daily. Claude reads the unsure ones in shadow mode: its opinions are saved, but they move nothing yet. Still to come: a dashboard.

## How it works

1. Once a day, `run_daily.py` checks the government file. If nothing changed, it logs the check and stops.
2. Each new recall is scored once. That prediction is locked and never rewritten.
3. The score decides the bucket: **Not flagged**, **Human review** or **High risk**.
4. The prediction is graded against the official class. Later changes to that class are logged.

"Not flagged" means "not predicted to be Class 1". It does not mean safe.

## Results so far (version 0)

History replayed blind: 890 recalls from 2023 to December 2026, each quarter scored by a model trained only on earlier quarters.

| Measure | Result |
|---|---|
| Class 1 recalls missed | 5 of 254 (2.0%) |
| Sent to human review | 428 of 890 (48%) |
| "High risk" calls that were right | 101 of 117 (86%) |

Live results are kept separate in `data/summary.json`.

## Claude as second reader (shadow mode)

For each recall in Human review, Claude gets CFIA's class definitions, the recall text, the model's scores and six similar earlier recalls with their official classes. It returns a class, a reason, and "sure" or "not sure".

First test: 23 unsure recalls from November and December 2026, after the model's training data ends.

| Method | Exact class right |
|---|---|
| Version 0 model alone | 16 of 23 |
| Copying the class of the closest past recall | 18 of 23 |
| Claude | 20 of 23 |

Claude was "sure" on 15 and right on 14 of those. **This is a small sample.** The gap between Claude and the model could still be luck, and most of the gain may come from showing it similar past recalls. It stays in shadow mode until there is more evidence.

## Known limits

- The official class is usually published with the recall, so this is a blind test, not an early warning.
- The model learns from wording only. It cannot see CFIA's internal risk assessment, and similar recalls sometimes get different classes.
- "What you should do" is not used as an input. It is mostly filled in for Class 1 recalls, so it gives away the answer.

## Files

| File | What it does |
|---|---|
| `run_daily.py` | The daily check |
| `triage.py` | Scoring rules, buckets and grading |
| `build_version.py` | Trains a model version and replays history |
| `second_reader.py` | Asks Claude for a second opinion, in shadow mode |
| `download_feed.py` | Downloads and checks the government file |
| `tests/` | Checks for edited recalls, late classes and broken files |
| `data/predictions.csv` | Every prediction and its grade |
| `data/claude_reads.csv` | Every Claude opinion, with its reason |
| `data/run_log.csv`, `data/events.csv` | Every run, and every change to a known recall |

Contains information licensed under the [Open Government Licence - Canada](https://open.canada.ca/en/open-government-licence-canada). Source: [Recalls and Safety Alerts dataset](https://open.canada.ca/data/en/dataset/d38de914-c94c-429b-8ab1-8776c31643e3).
