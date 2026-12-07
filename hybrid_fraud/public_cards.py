"""Replay hourly review queues on the ULB/Worldline two-day card dataset."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier


SOURCE_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
SOURCE_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
INPUTS = [f"V{i}" for i in range(1, 29)] + ["Amount"]
DAY = 24 * 3600
BUDGET = 5


def hourly_queue(hours, scores, labels, capacity):
    """Rank after each hour closes. Original row order breaks equal-score ties."""
    if capacity < 1 or not (len(hours) == len(scores) == len(labels)):
        raise ValueError("Expected aligned inputs and a positive hourly capacity")
    rows = []
    for hour in np.unique(hours):
        candidates = np.flatnonzero(hours == hour)
        order = np.argsort(-scores[candidates], kind="stable")[:capacity]
        rows.append(dict(hour=int(hour), transactions=len(candidates),
                         frauds=int(labels[candidates].sum()), reviewed=len(order),
                         caught=int(labels[candidates[order]].sum())))
    return rows


def split_days(seconds):
    if np.any(seconds < 0) or np.any(seconds >= 2 * DAY):
        raise ValueError("Expected the source dataset's first two elapsed days")
    return seconds < DAY, seconds >= DAY


def run(path, output):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError("CSV differs from the cited public dataset")
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader) != ["Time", *INPUTS, "Class"]:
            raise ValueError("Unexpected source fields")
        records = np.loadtxt(stream, delimiter=",", quotechar='"', dtype=float)
    seconds, features, labels = records[:, 0], records[:, 1:-1], records[:, -1].astype(int)
    train, test = split_days(seconds)
    hours = seconds[test].astype(int) // 3600
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    tree = XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.1,
                         tree_method="hist", n_jobs=1, random_state=42)
    scores = {"largest_amount": features[test, -1]}
    with threadpool_limits(limits=1):
        for name, model in [("logistic", logistic), ("xgboost", tree)]:
            model.fit(features[train], labels[train])
            scores[name] = model.predict_proba(features[test])[:, 1]
    summary = {"source": SOURCE_URL, "sha256": digest, "features": INPUTS,
               "split_seconds": DAY, "reviews_per_hour": BUDGET,
               "train_rows": int(train.sum()), "train_frauds": int(labels[train].sum()),
               "test_rows": int(test.sum()), "test_frauds": int(labels[test].sum()),
               "models": {}}
    # Include elapsed time and the released class in the definition of an exact duplicate.
    # Sorting the first indices restores input order for tied scores in the retained sample.
    first = np.sort(np.unique(records[test], axis=0, return_index=True)[1])
    unique_hours, unique_labels = hours[first], labels[test][first]
    sensitivity = {"test_rows":len(first), "test_frauds":int(unique_labels.sum()), "models":{}}
    audit = []
    for name, prediction in scores.items():
        rows = hourly_queue(hours, prediction, labels[test], BUDGET)
        audit.extend(dict(model=name, **row) for row in rows)
        caught = sum(r["caught"] for r in rows)
        reviewed = sum(r["reviewed"] for r in rows)
        summary["models"][name] = dict(reviewed=reviewed, caught=caught,
            precision=caught / reviewed, recall=caught / summary["test_frauds"],
            average_precision=float(average_precision_score(labels[test], prediction)))
        unique_rows = hourly_queue(unique_hours, prediction[first], unique_labels, BUDGET)
        sensitivity["models"][name] = {"caught":sum(r["caught"] for r in unique_rows),
                                       "reviewed":sum(r["reviewed"] for r in unique_rows)}
    summary["exact_duplicate_sensitivity"] = sensitivity
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    with (output / "hourly.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(audit[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(audit)
    print(json.dumps(summary["models"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.csv, args.out)
