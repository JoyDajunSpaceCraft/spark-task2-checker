#!/usr/bin/env python3
"""LoRA fine-tuning of the checker on {"claim", "evidence", "label"} rows.

Each training sequence is exactly what the package scores with checker_prompt_style=plain:

    checker_prompt(claim, evidence) + " " + label

tokenised as tokenizer(prompt, add_special_tokens=True) followed by
tokenizer(" " + label, add_special_tokens=False). The loss is taken on the label tokens only.

    python training/train_checker.py --config training/config.yaml --set model_path=/models/Qwen3-8B

Logs go to <output_dir>/train_log.jsonl (no experiment tracker, no network)."""
import argparse
import json
import math
import os
import random
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402
import yaml  # noqa: E402

from common import CHECKER_LABELS, LABEL_PREFIX, checker_prompt, metrics, read_jsonl  # noqa: E402


def load_config(path, overrides):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, _, val = item.partition("=")
        if key not in cfg:
            raise SystemExit(f"unknown config key: {key}")
        cfg[key] = yaml.safe_load(val)
    return cfg


def encode(tok, row, cfg):
    """Token ids of prompt and label. Evidence is shortened until the sequence fits max_tokens."""
    ev = row["evidence"][:cfg["max_evidence_chars"]]
    l_ids = tok(LABEL_PREFIX + row["label"], add_special_tokens=False).input_ids + [tok.eos_token_id]
    while True:
        p_ids = tok(checker_prompt(row["claim"], ev), add_special_tokens=True).input_ids
        if len(p_ids) + len(l_ids) <= cfg["max_tokens"] or len(ev) < 200:
            return p_ids, l_ids
        ev = ev[:int(len(ev) * 0.9)]


def batches(items, size, rng=None):
    """Batches of similar length. With rng: shuffled (training); without: fixed order (evaluation)."""
    order = list(range(len(items)))
    if rng:
        rng.shuffle(order)
        chunks = [sorted(order[i:i + size * 50], key=lambda j: len(items[j][0])) for i in range(0, len(order), size * 50)]
        out = [c[i:i + size] for c in chunks for i in range(0, len(c), size)]
        rng.shuffle(out)
        return out
    order.sort(key=lambda j: len(items[j][0]))
    return [order[i:i + size] for i in range(0, len(order), size)]


def collate_train(items, idx, pad_id, device):
    seqs = [items[j][0] + items[j][1] for j in idx]
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), n), dtype=torch.long)
    lab = torch.full((len(seqs), n), -100, dtype=torch.long)
    for r, j in enumerate(idx):
        p, l = items[j]
        ids[r, :len(p) + len(l)] = torch.tensor(p + l)
        att[r, :len(p) + len(l)] = 1
        lab[r, len(p):len(p) + len(l)] = torch.tensor(l)
    return ids.to(device), att.to(device), lab.to(device)


@torch.no_grad()
def evaluate(model, items, gold, first_ids, pad_id, batch_size, device):
    """Predict the label whose first token is most likely after the prompt (what the package does)."""
    model.eval()
    pred = [None] * len(items)
    fid = torch.tensor(first_ids, device=device)
    for idx in batches(items, batch_size):
        n = max(len(items[j][0]) for j in idx)
        ids = torch.full((len(idx), n), pad_id, dtype=torch.long)
        att = torch.zeros((len(idx), n), dtype=torch.long)
        for r, j in enumerate(idx):  # left padding: the last position is the next-token position
            p = items[j][0]
            ids[r, n - len(p):] = torch.tensor(p)
            att[r, n - len(p):] = 1
        logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits[:, -1, :].float()
        for j, k in zip(idx, logits[:, fid].argmax(dim=-1).tolist()):
            pred[j] = CHECKER_LABELS[k]
    model.train()
    return metrics(gold, pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="training/config.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(cfg["output_dir"], exist_ok=True)
    with open(os.path.join(cfg["output_dir"], "run_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    log_path = os.path.join(cfg["output_dir"], "train_log.jsonl")

    def log(**kw):
        kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(log_path, "a") as f:
            f.write(json.dumps(kw) + "\n")
        print(json.dumps(kw), flush=True)

    tok = AutoTokenizer.from_pretrained(cfg["model_path"], local_files_only=True, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    first_ids = [tok(LABEL_PREFIX + lab, add_special_tokens=False).input_ids[0] for lab in CHECKER_LABELS]
    if len(set(first_ids)) != len(CHECKER_LABELS):
        raise SystemExit("two labels start with the same token for this tokenizer; first-token scoring would be ambiguous")

    train_rows = read_jsonl(cfg["train_file"], cfg["max_train_rows"])
    dev_rows = read_jsonl(cfg["dev_file"], cfg["max_dev_rows"])
    train = [encode(tok, r, cfg) for r in train_rows]
    dev = [encode(tok, r, cfg) for r in dev_rows]
    dev_gold = [r["label"] for r in dev_rows]

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[cfg["dtype"]]
    model = AutoModelForCausalLM.from_pretrained(cfg["model_path"], torch_dtype=dtype, local_files_only=True,
                                                 trust_remote_code=False).to(device)
    if cfg["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
                                             lora_dropout=cfg["lora_dropout"],
                                             target_modules=list(cfg["lora_target_modules"])))
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    steps_per_epoch = math.ceil(math.ceil(len(train) / cfg["batch_size"]) / cfg["grad_accum"])
    total = steps_per_epoch * cfg["epochs"]
    if cfg["max_steps"]:
        total = min(total, cfg["max_steps"])
    sched = get_cosine_schedule_with_warmup(opt, int(cfg["warmup_ratio"] * total), total)
    log(event="start", train_rows=len(train), dev_rows=len(dev), total_steps=total, device=device,
        trainable_params=sum(p.numel() for p in params))

    rng = random.Random(cfg["seed"])
    best = {"macro_f1": -1.0}
    step, t0, running = 0, time.time(), []

    def run_eval(epoch):
        nonlocal best
        m = evaluate(model, dev, dev_gold, first_ids, tok.pad_token_id, cfg["eval_batch_size"], device)
        log(event="dev", epoch=epoch, step=step, accuracy=m["accuracy"], macro_f1=m["macro_f1"],
            f1={k: v["f1"] for k, v in m["per_class"].items()})
        if m["macro_f1"] > best["macro_f1"]:
            best = {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"], "step": step, "epoch": epoch}
            model.save_pretrained(cfg["output_dir"])
            with open(os.path.join(cfg["output_dir"], "dev_metrics.json"), "w") as f:
                json.dump({"best": best, "metrics": m}, f, indent=2)

    done = False
    for epoch in range(1, cfg["epochs"] + 1):
        bs = batches(train, cfg["batch_size"], rng)
        for bi, idx in enumerate(bs):
            ids, att, lab = collate_train(train, idx, tok.pad_token_id, device)
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            (loss / cfg["grad_accum"]).backward()
            running.append(loss.item())
            if (bi + 1) % cfg["grad_accum"] == 0 or bi + 1 == len(bs):
                torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"])
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % cfg["log_every_steps"] == 0 or step == total:
                    log(event="train", epoch=epoch, step=step, loss=sum(running) / len(running),
                        lr=sched.get_last_lr()[0], minutes=(time.time() - t0) / 60)
                    running = []
                if cfg["eval_every_steps"] and step % cfg["eval_every_steps"] == 0:
                    run_eval(epoch)
                if step >= total:
                    done = True
                    break
        run_eval(epoch)
        if done:
            break
    log(event="end", best=best, minutes=(time.time() - t0) / 60, adapter_dir=cfg["output_dir"],
        peak_gpu_gb=torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0)


if __name__ == "__main__":
    main()
