"""The scoring rules, shared by the daily run and by new model versions."""
import hashlib

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

CLASSES = {"Class 1": 1, "Class 2": 2, "Class 3": 3}
TRAIN_FROM = "2018-01-01"
HALF_LIFE_DAYS = 1095       # a three-year-old recall counts half as much as a new one
MAX_MISS = 0.02             # share of past Class 1 recalls allowed below the lower cut-off
MIN_PRECISION = 0.85        # share of past "high risk" calls that must truly be Class 1
MIN_HIGH_CALLS = 15
LOOKBACK_QUARTERS = 8

NOT_FLAGGED, REVIEW, HIGH = "Not flagged", "Human review", "High risk"


def fingerprint(r):
    """Changes when any text the model reads changes."""
    return hashlib.sha256("\x1f".join(r[k] for k in ("Title", "Product", "Issue", "Category")).encode()).hexdigest()[:16]


def features(food):
    """Only these four fields are used. The class and 'What you should do' are never model inputs."""
    d = pd.DataFrame(food)
    return pd.DataFrame({
        "text": (d["Title"] + " " + d["Product"] + " " + d["Issue"]).str.lower(),
        "issue": d["Issue"].replace("", "none"),
        "category": d["Category"],
    })


def fit(x, y, dates):
    columns = ColumnTransformer([
        ("text", TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True), "text"),
        ("issue", OneHotEncoder(handle_unknown="ignore", min_frequency=3), ["issue"]),
        ("category", OneHotEncoder(handle_unknown="ignore", min_frequency=3), ["category"]),
    ])
    weight = 0.5 ** ((dates.max() - dates).dt.days / HALF_LIFE_DAYS)
    return make_pipeline(columns, LogisticRegression(max_iter=4000, C=2)).fit(
        x, y, logisticregression__sample_weight=weight)


def cutoffs(p1, y):
    """Set the two bucket cut-offs from past blind scores."""
    grid = np.round(np.arange(0.01, 0.99, 0.01), 2)
    low = max([c for c in grid if ((p1 < c) & (y == 1)).sum() <= MAX_MISS * (y == 1).sum()], default=0.0)
    high = min([c for c in grid if (p1 >= c).sum() >= MIN_HIGH_CALLS and (y[p1 >= c] == 1).mean() >= MIN_PRECISION],
               default=1.01)
    return float(low), float(max(low, high))


def bucket(p1, low, high):
    return NOT_FLAGGED if p1 < low else HIGH if p1 >= high else REVIEW


def outcome(bucket_name, official):
    """Grade a locked prediction against the official class."""
    if official not in CLASSES:
        return "Waiting for class"
    if bucket_name == REVIEW:
        return "Sent to review"
    high = official == "Class 1"
    if bucket_name == HIGH:
        return "Right" if high else "False alarm"
    return "Missed high risk" if high else "Right"


def summarize(p):
    """Headline numbers for a table of predictions."""
    g = p[p["official_class"].isin(CLASSES)]
    ones = g["official_class"] == "Class 1"
    count = lambda b: int((g["bucket"] == b).sum())
    out = {
        "scored": len(p), "graded": len(g), "waiting_for_class": len(p) - len(g),
        "class_1": int(ones.sum()),
        "not_flagged": count(NOT_FLAGGED), "human_review": count(REVIEW), "high_risk": count(HIGH),
        "missed_high_risk": int((g["outcome"] == "Missed high risk").sum()),
        "false_alarms": int((g["outcome"] == "False alarm").sum()),
        "class_1_sent_to_review": int((ones & (g["bucket"] == REVIEW)).sum()),
        "exact_class_right": int((g["predicted_class"] == g["official_class"]).sum()),
    }
    out["missed_rate"] = round(out["missed_high_risk"] / out["class_1"], 4) if out["class_1"] else None
    out["review_share"] = round(out["human_review"] / len(g), 4) if len(g) else None
    out["high_risk_precision"] = round(1 - out["false_alarms"] / out["high_risk"], 4) if out["high_risk"] else None
    return out


def past_table(food):
    """Classified recalls, for finding similar past cases."""
    d = pd.DataFrame([{"nid": r["NID"], "last_updated": r["Last updated"], "title": " ".join(r["Title"].split()), "issue": r["Issue"],
                       "category": r["Category"], "official_class": r["Recall class"].strip()} for r in food])
    return d[d["official_class"].isin(CLASSES) & (d["last_updated"] >= TRAIN_FROM)]
