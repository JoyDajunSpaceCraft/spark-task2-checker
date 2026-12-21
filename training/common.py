"""Shared by train_checker.py and eval_checker.py: data loading and metrics."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from checker_pkg.prompts import CHECKER_LABELS, checker_prompt  # noqa: E402,F401

LABEL_PREFIX = " "  # the label follows "LABEL:" after one space (package style "plain")


def read_jsonl(path, limit=0):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows[:limit] if limit else rows


def metrics(gold, pred, labels=CHECKER_LABELS):
    """Accuracy, per-class precision / recall / F1, macro F1, confusion matrix (rows = gold)."""
    conf = {g: {p: 0 for p in labels} for g in labels}
    for g, p in zip(gold, pred):
        conf[g][p] += 1
    per = {}
    for lab in labels:
        tp = conf[lab][lab]
        n_pred = sum(conf[g][lab] for g in labels)
        n_gold = sum(conf[lab].values())
        prec = tp / n_pred if n_pred else 0.0
        rec = tp / n_gold if n_gold else 0.0
        per[lab] = {"precision": prec, "recall": rec,
                    "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "support": n_gold}
    n = len(gold)
    return {"n": n, "accuracy": sum(conf[lab][lab] for lab in labels) / n if n else 0.0,
            "macro_f1": sum(per[lab]["f1"] for lab in labels) / len(labels),
            "per_class": per, "confusion": conf}
