# Food Recall Triage

A risk triage system for Canadian food recalls. It predicts how the Canadian Food Inspection Agency (CFIA) will classify a recall, then grades itself against the official class.

**Not for safety decisions.** For real recall information, use the official [Recalls and Safety Alerts](https://recalls-rappels.canada.ca/en) site.

**Status:** version 0 scores recalls daily. Claude reads every new recall too, and their combined decision is the official result, as an early trial. The public results page is in `docs/` and reads the daily results by itself.

## How it works

1. Once a day, `run_daily.py` checks the government file. If nothing changed, it logs the check and stops.
2. Each new recall is scored once. That prediction is locked and never rewritten.
3. Claude reads the same recall independently. The two opinions together decide the bucket: **Not flagged**, **Human review** or **High risk**.
4. The decision is saved once in `data/decision_log.csv` with its rule, model and prompt version, and is never rewritten. Before saving, every run checks that no old row changed.
5. The decision is graded against the official class. Later changes to that class are logged.

"Not flagged" means "not predicted to be Class 1". It does not mean safe.

## Results so far (version 0)

History replayed blind: 890 recalls from 2023 to December 2026, each quarter scored by a model trained only on earlier quarters.

| Measure | Result |
|---|---|
| Class 1 recalls missed | 5 of 254 (2.0%) |
| Sent to human review | 428 of 890 (48%) |
| "High risk" calls that were right | 101 of 117 (86%) |

Live results are kept separate in `data/summary.json`.

## Claude and the model together (early trial)

Claude reads every new recall. It gets CFIA's class definitions, the recall text and six similar earlier recalls with their official classes. It does not see the official class or the model's opinion. It returns a class, a reason, and "sure" or "not sure".

- **Same class, and Claude is sure:** sorted automatically.
- **Different classes, or Claude has a reservation:** a person decides.
- **Claude could not read it yet:** a person decides.
- **The model is not confident enough:** a person decides. It needs 45% to agree on high risk and 60% to agree on not high risk. In the 2023 to 2026 replay (model alone), high-risk calls under 45% were right 7 of 24 times, and 51 of 173 not-high-risk calls under 60% were really high risk.

All 40 classified food recalls from November 4 to December 24, 2026, after Claude's training data ends. 36 were a test run on December 24, 2 were started by hand, and only 2 were handled by the scheduled run. Each decision counts as it was first made:

| | Model alone | Claude and model together |
|---|---|---|
| Exact class right | 25 of 40 | Claude: 31 of 40 |
| Sent to a person | 25 | 20 |
| High-risk recalls caught automatically (of 17) | 2 | 9 |
| High-risk recalls missed | 0 | 1 |
| False alarms | 0 | 1 |

**The one false alarm was decided before the confidence limits existed.** With today's rule it would have gone to a person, but the limits were added after seeing it, so that is not proof that they work. Only new recalls can show that.

**A free lookup does as well so far.** Copying the official class of the closest past recall also gets 31 of 40 right.

**This is a small sample.** Claude's lead over the model could still be luck. Every opinion is in `data/claude_reads.csv` and every combined decision in `data/decisions.csv`.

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
| `second_reader.py` | Claude's reading and the combined rule |
| `download_feed.py` | Downloads and checks the government file |
| `tests/` | Checks for edited recalls, late classes and broken files |
| `data/predictions.csv` | Every prediction and its grade |
| `data/claude_reads.csv` | Every Claude opinion, with its reason |
| `record.py`, `data/decision_log.csv` | The locked record of decisions, and the check that protects it |
| `data/decisions.csv` | The locked decisions with today's official class and grade |
| `data/run_log.csv`, `data/events.csv` | Every run, including stopped ones, and every change to a known recall |

Contains information licensed under the [Open Government Licence - Canada](https://open.canada.ca/en/open-government-licence-canada). Source: [Recalls and Safety Alerts dataset](https://open.canada.ca/data/en/dataset/d38de914-c94c-429b-8ab1-8776c31643e3).

## The website

`site/index.html` is the dashboard. `build_site_data.py` prepares `data/site.json` and the Excel file after every check. Two small server functions in `netlify/functions` start a check (Refresh button) and hand over the newest results. The GitHub key they need is a private setting on the host and is never in the code.
