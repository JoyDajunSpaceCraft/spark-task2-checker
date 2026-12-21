#!/usr/bin/env python3
"""Compare the untrained base model with the trained student on a test file.

Both models are run through checker_pkg itself (same loader, same prompt, same scoring):
  base     checker_prompt_style=chat,  no adapter      (the package default)
  student  checker_prompt_style=plain, LoRA adapter
The predicted label is the one with the highest probability; no threshold is tuned.

    python training/eval_checker.py --model_path /models/Qwen3-8B \
        --adapter_path adapters/checker-qwen3-8b-lora --test_file data/checker/test.jsonl \
        --out_dir adapters/checker-qwen3-8b-lora/eval
"""
import argparse
import json
import os
import re

from common import CHECKER_LABELS, checker_prompt, metrics, read_jsonl

from checker_pkg.backend import get_model  # noqa: E402  (common.py puts the repository root on sys.path)

_UPSTREAM = re.compile(r"CLAIM:\n(.*?)\n\nEVIDENCE:\n(.*?)\n\nLabel:\s*$", re.S)


def load_rows(path, limit):
    """Rows of {"claim","evidence","label"}; also accepts upstream {"prompt","label"} rows."""
    rows = []
    for r in read_jsonl(path):
        if "claim" not in r:
            m = _UPSTREAM.search(r["prompt"])
            if not m:
                continue
            r = {"claim": m.group(1), "evidence": m.group(2), "label": r["label"], "source": "upstream"}
        rows.append(r)
    return rows[:limit] if limit else rows


def predict(model, rows, style, max_chars, batch_size):
    texts = [checker_prompt(r["claim"], r["evidence"][:max_chars]) for r in rows]
    if style == "chat":
        texts = [model.chat([{"role": "user", "content": t}]) for t in texts]
        probs = model.label_probs(texts, CHECKER_LABELS, "", False, batch_size)
    else:
        probs = model.label_probs(texts, CHECKER_LABELS, " ", True, batch_size)
    return [max(CHECKER_LABELS, key=lambda lab: p[lab]) for p in probs]


def table(name, results):
    lines = [f"### {name}", "",
             "| Model | n | Accuracy | Macro F1 | F1 entailed | F1 contradicted | F1 neutral |", "|---|---|---|---|---|---|---|"]
    for model, m in results.items():
        f1 = m["per_class"]
        lines.append(f"| {model} | {m['n']} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} | "
                     + " | ".join(f"{f1[lab]['f1']:.3f}" for lab in CHECKER_LABELS) + " |")
    for model, m in results.items():
        lines += ["", f"{model}: precision / recall per class, and confusion matrix (rows = gold, columns = predicted)", "",
                  "| | precision | recall | " + " | ".join(f"pred {lab}" for lab in CHECKER_LABELS) + " |", "|---|---|---|---|---|---|"]
        for lab in CHECKER_LABELS:
            pc = m["per_class"][lab]
            lines.append(f"| {lab} | {pc['precision']:.3f} | {pc['recall']:.3f} | "
                         + " | ".join(str(m["confusion"][lab][p]) for p in CHECKER_LABELS) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--adapter_path", default="", help="LoRA adapter of the student; empty = evaluate the base model only")
    ap.add_argument("--test_file", default="data/checker/test.jsonl")
    ap.add_argument("--extra_file", action="append", default=[],
                    help="NAME=PATH of another labelled file to score as well (may be given several times)")
    ap.add_argument("--out_dir", default="eval_out")
    ap.add_argument("--max_passage_chars", type=int, default=3000)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N rows (dry run)")
    a = ap.parse_args()

    sets = {"test": load_rows(a.test_file, a.limit)}
    for item in a.extra_file:
        name, _, path = item.partition("=")
        sets[name] = load_rows(path, a.limit)
    systems = [("base (untrained, chat prompt)", "", "chat")]
    if a.adapter_path:
        systems.append(("student (LoRA, plain prompt)", a.adapter_path, "plain"))

    preds = {}
    for name, adapter, style in systems:
        model = get_model(a.model_path, adapter)
        for sname, rows in sets.items():
            preds[(name, sname)] = predict(model, rows, style, a.max_passage_chars, a.batch_size)

    report, md = {}, []
    for sname, rows in sets.items():
        gold = [r["label"] for r in rows]
        subsets = {sname: list(range(len(rows)))}
        sources = sorted({r.get("source", "") for r in rows})
        if len(sources) > 1:
            for src in sources:
                subsets[f"{sname} / {src}"] = [i for i, r in enumerate(rows) if r.get("source", "") == src]
        for sub, idx in subsets.items():
            report[sub] = {name: metrics([gold[i] for i in idx], [preds[(name, sname)][i] for i in idx])
                           for name, _, _ in systems}
            md.append(table(sub, report[sub]))

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "eval_results.json"), "w") as f:
        json.dump({"args": vars(a), "results": report}, f, indent=2)
    with open(os.path.join(a.out_dir, "eval_results.md"), "w") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
