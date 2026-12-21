#!/usr/bin/env python3
"""Build train / dev / test files for the checker from SciFact and HealthVer.

Output rows: {"claim", "evidence", "label", "source", "group"} with label in
entailed / contradicted / neutral. Rows are split by connected group, so that no
claim and no evidence document is on two sides (see `split_groups`).

    python training/prepare_data.py --raw_dir data/raw --out_dir data/checker
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import random

LABELS = ("entailed", "contradicted", "neutral")


def load_scifact(d):
    """One row per (claim, cited abstract). Evidence = title + whole abstract.

    A cited abstract annotated SUPPORT / CONTRADICT gives entailed / contradicted.
    A claim with no evidence at all, paired with each abstract it cites, gives neutral
    (the standard SciFact not-enough-info construction). The test split has no labels."""
    corpus = {}
    with open(os.path.join(d, "corpus.jsonl"), encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            text = doc["title"].strip() + " " + " ".join(s.strip() for s in doc["abstract"])
            corpus[str(doc["doc_id"])] = text.strip()
    rows = []
    for split in ("train", "dev"):
        with open(os.path.join(d, f"claims_{split}.jsonl"), encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                claim = c["claim"].strip()
                ckey = f"scifact:claim:{c['id']}"
                if c["evidence"]:
                    for doc_id, sets in c["evidence"].items():
                        labs = {s["label"] for s in sets}
                        if len(labs) != 1:
                            continue  # an abstract annotated both ways for one claim
                        lab = {"SUPPORT": "entailed", "CONTRADICT": "contradicted"}[labs.pop()]
                        rows.append((claim, corpus[str(doc_id)], lab, "scifact", [ckey, f"scifact:doc:{doc_id}"]))
                else:
                    for doc_id in c["cited_doc_ids"]:
                        rows.append((claim, corpus[str(doc_id)], "neutral", "scifact", [ckey, f"scifact:doc:{doc_id}"]))
    return rows


def load_healthver(d):
    """One row per official pair. The official train/dev/test files are merged and
    re-split here, because they share evidence texts (and all share questions)."""
    lab_map = {"Supports": "entailed", "Refutes": "contradicted", "Neutral": "neutral"}
    rows = []
    for split in ("train", "dev", "test"):
        with open(os.path.join(d, f"healthver_{split}.csv"), encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                claim, ev = r["claim"].strip(), r["evidence"].strip()
                if not claim or not ev or r["label"] not in lab_map:
                    continue
                # HealthVer gives no document id; the search question is the unit that keeps
                # all evidence retrieved for one topic together.
                rows.append((claim, ev, lab_map[r["label"]], "healthver",
                             [f"healthver:q:{r['question'].strip().lower()}",
                              "healthver:ev:" + hashlib.md5(ev.encode()).hexdigest(),
                              "healthver:claim:" + hashlib.md5(claim.encode()).hexdigest()]))
    return rows


def split_groups(rows, dev_frac, test_frac, seed):
    """Union-find over the keys of every row (claim, document, question): rows that share
    any key land in one group, and a whole group goes to a single split."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for *_, keys in rows:
        for k in keys[1:]:
            parent[find(k)] = find(keys[0])
    groups = collections.defaultdict(list)
    for i, (*_, keys) in enumerate(rows):
        groups[find(keys[0])].append(i)
    by_source = collections.defaultdict(list)
    for g, idx in groups.items():
        by_source[rows[idx[0]][3]].append(g)
    out = {"train": [], "dev": [], "test": []}
    info = {}
    for source, gs in sorted(by_source.items()):
        gs.sort()
        random.Random(f"{seed}:{source}").shuffle(gs)
        total = sum(len(groups[g]) for g in gs)
        want = {"test": test_frac * total, "dev": dev_frac * total}
        have = {"test": 0, "dev": 0}
        for g in gs:  # fill test, then dev, with whole groups; the rest is train
            n = len(groups[g])
            dest = "train"
            for s in ("test", "dev"):
                if have[s] + n <= want[s] * 1.05:
                    dest = s
                    have[s] += n
                    break
            out[dest] += [(i, g) for i in groups[g]]
        info[source] = {"groups": len(gs), "largest_group_rows": max(len(groups[g]) for g in gs), "rows": total}
    return out, info


def balance(items, rows, max_ratio, seed):
    """Down-sample the larger classes of the training split to max_ratio x the smallest class."""
    by_lab = collections.defaultdict(list)
    for it in items:
        by_lab[rows[it[0]][2]].append(it)
    cap = int(max_ratio * min(len(v) for v in by_lab.values()))
    rng = random.Random(seed)
    kept = []
    for lab in LABELS:
        v = sorted(by_lab[lab])
        rng.shuffle(v)
        kept += v[:cap]
    return sorted(kept)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", default="data/raw")
    ap.add_argument("--out_dir", default="data/checker")
    ap.add_argument("--sources", default="scifact,healthver")
    ap.add_argument("--dev_frac", type=float, default=0.1)
    ap.add_argument("--test_frac", type=float, default=0.15)
    ap.add_argument("--max_class_ratio", type=float, default=1.5,
                    help="train only: largest class <= this x smallest class; 0 = keep all rows")
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()

    loaders = {"scifact": load_scifact, "healthver": load_healthver}
    rows, seen = [], set()
    for s in a.sources.split(","):
        for r in loaders[s](os.path.join(a.raw_dir, s)):
            if (r[0], r[1]) not in seen:  # drop exact duplicate pairs
                seen.add((r[0], r[1]))
                rows.append(r)
    splits, info = split_groups(rows, a.dev_frac, a.test_frac, a.seed)
    stats = {"seed": a.seed, "sources": a.sources.split(","), "grouping": info,
             "train_before_balancing": dict(collections.Counter(rows[i][2] for i, _ in splits["train"]))}
    if a.max_class_ratio > 0:
        splits["train"] = balance(splits["train"], rows, a.max_class_ratio, a.seed)

    # no group may be on two sides
    side = {}
    for s, items in splits.items():
        for _, g in items:
            assert side.setdefault(g, s) == s, f"group {g} is in two splits"

    os.makedirs(a.out_dir, exist_ok=True)
    stats["splits"] = {}
    for s, items in splits.items():
        items = sorted(items)
        random.Random(a.seed).shuffle(items)
        with open(os.path.join(a.out_dir, f"{s}.jsonl"), "w", encoding="utf-8") as f:
            for i, g in items:
                claim, ev, lab, source, _ = rows[i]
                f.write(json.dumps({"claim": claim, "evidence": ev, "label": lab, "source": source, "group": g},
                                   ensure_ascii=False) + "\n")
        cnt = collections.Counter((rows[i][3], rows[i][2]) for i, _ in items)
        stats["splits"][s] = {"rows": len(items),
                              "labels": {lab: sum(cnt[(src, lab)] for src in loaders) for lab in LABELS},
                              "by_source": {src: {lab: cnt[(src, lab)] for lab in LABELS}
                                            for src in loaders if any(cnt[(src, lab)] for lab in LABELS)}}
    with open(os.path.join(a.out_dir, "split_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
