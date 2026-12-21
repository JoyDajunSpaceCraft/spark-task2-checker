"""CLI: python -m checker_pkg --input examples/example_input.json --model_path /models/Qwen3-4B

--input is a JSON file holding one object {"question", "answer", "passages"} or a
list of such objects, or a .jsonl file with one object per line. The model is
loaded once. Output: the check() result (a list of results for a list / .jsonl)."""
import argparse
import json
import sys
from dataclasses import fields

from . import check
from .config import CheckerConfig


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m checker_pkg", description=__doc__.split("\n\n")[0])
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="-", help="output file (default: stdout)")
    for f in fields(CheckerConfig):
        ap.add_argument("--" + f.name, default=None, help=f"default: {f.default!r}")
    args = ap.parse_args(argv)
    cfg = {f.name: getattr(args, f.name) for f in fields(CheckerConfig) if getattr(args, f.name) is not None}
    with open(args.input, encoding="utf-8") as fh:
        if args.input.endswith(".jsonl"):
            items, many = [json.loads(line) for line in fh if line.strip()], True
        else:
            data = json.load(fh)
            items, many = (data, True) if isinstance(data, list) else ([data], False)
    out = []
    for it in items:
        res = check(it["question"], it["answer"], it["passages"], cfg)
        if "id" in it:
            res = {"id": it["id"], **res}
        out.append(res)
    text = json.dumps(out if many else out[0], ensure_ascii=False, indent=2)
    if args.output == "-":
        print(text)
    else:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    sys.exit(main())
