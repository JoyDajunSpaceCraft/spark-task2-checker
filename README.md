# spark-task2-checker

An offline claim checker for the NLM **SPARK Challenge, PubMed/PMC Task 2 (Open-Ended Exploratory Information Needs)**.
The full system is retrieval → answer generation → **checker** → output; this repository is only the checker.
It takes a question, a generated answer and the retrieved passages, splits the answer into claims, labels each claim
`supported` / `contradicted` / `not_enough_evidence` against the passages, and lists the claims on which two documents disagree.
The caller can then drop unsupported sentences, attach citations and flag conflicts.

Everything runs locally: one open-weight model (Qwen3 by default) loaded from a directory, no network access, no closed API.
The prompts come from [MedicalRagChecker](https://github.com/JoyDajunSpaceCraft/MedicalRagChecker); `AUDIT.md` lists what was taken from it and what was left out.

## Install

```bash
pip install -r requirements.txt        # torch 2.8.0, transformers 4.56.1, peft 0.17.1 (the versions used here; Qwen3 needs transformers 4.51+)
pip install -e .                       # optional; the package also runs from the repository root
```

Put the model in a local directory (for example `Qwen/Qwen3-8B` from Hugging Face, downloaded beforehand; in Docker, copy it into the image).
Nothing is downloaded at run time: the package sets `HF_HUB_OFFLINE=1` and loads with `local_files_only=True`, `trust_remote_code=False`.

## Run

```bash
python -m checker_pkg --input examples/example_input.json --model_path /models/Qwen3-8B
```

This prints the JSON described below (two claims, one conflict between `PMID:1001` and `PMID:1002`).
`--input` is a JSON object, a JSON list of objects, or a `.jsonl` file; with a list or `.jsonl` the model is loaded once and a list of results is returned. `--output FILE` writes to a file.

From Python (the only public function):

```python
from checker_pkg import check

result = check(
    question="Does vitamin D supplementation reduce fracture risk in older adults?",
    answer="Vitamin D supplementation reduces the risk of fractures in older adults.",
    passages=[{"doc_id": "PMID:1001", "text": "..."}, {"doc_id": "PMID:1002", "text": "..."}],
    config={"model_path": "/models/Qwen3-8B"},      # or set CHECKER_MODEL_PATH
)
```

The model stays in memory between calls in the same process.

## Input

| Field | Type | Meaning |
|---|---|---|
| `question` | string | The question. |
| `answer` | string | The generated answer to check. |
| `passages` | list of `{"doc_id": string, "text": string}` | Retrieved passages. Several passages may share a `doc_id` (chunks of one paper). |

## Output

```json
{
  "claims": [
    {
      "claim": "Vitamin D supplementation reduces the risk of fractures in older adults",
      "label": "supported",
      "evidence": [
        {"doc_id": "PMID:1001", "text": "In this randomized trial ... (relative risk 0.78).", "stance": "supports", "score": 1.0},
        {"doc_id": "PMID:1002", "text": "Among older adults, vitamin D supplementation did not reduce ...", "stance": "contradicts", "score": 1.0}
      ],
      "answer_sentence": {"index": 0, "text": "Vitamin D supplementation reduces the risk of fractures in older adults."}
    }
  ],
  "conflicts": [
    {
      "claim_index": 0,
      "claim": "Vitamin D supplementation reduces the risk of fractures in older adults",
      "supporting": [{"doc_id": "PMID:1001", "text": "...", "score": 1.0}],
      "contradicting": [{"doc_id": "PMID:1002", "text": "...", "score": 1.0}]
    }
  ],
  "meta": {"n_passages": 3, "n_claims": 2, "n_pairs_checked": 6, "seconds_extract": 0.87, "seconds_check": 0.07, "seconds": 0.94}
}
```

- `label`: `supported` (at least one passage supports the claim), `contradicted` (a passage contradicts it and none supports it more strongly), `not_enough_evidence` (no passage does either; `evidence` is then empty).
- `evidence[].text` is copied verbatim from the passage: the `snippet_sentences` consecutive sentences that share most words with the claim. `stance` is `supports` or `contradicts`; `score` is the model probability of that stance for the whole passage.
- `answer_sentence`: the sentence of the answer the claim most likely came from (word overlap), so that a caller can delete or cite that sentence.
- `conflicts`: claims that one document supports and a different document contradicts. Such a claim keeps the label of the stronger side and carries both sides in `evidence`.

## How it works

1. **Claim extraction.** The local model receives the MedicalRagChecker extraction prompt (`checker_pkg/prompts.py`, wording unchanged) and returns a JSON array of claims.
2. **Evidence check.** Every claim is paired with every passage and the model scores the three labels of the MedicalRagChecker checker prompt (`entailed / contradicted / neutral`) from the next-token probabilities: one forward pass per pair, no generation.
3. **Aggregation.** Thresholds turn the per-passage probabilities into the claim label, the evidence list and the conflicts.

## Configuration

Each key can be given in the `config` dict, as an environment variable `CHECKER_<KEY IN UPPER CASE>`, or as a CLI flag `--<key>`.

| Key | Default | Meaning |
|---|---|---|
| `model_path` | (required) | Local directory of the chat model used for claim extraction. |
| `checker_model_path` | same as `model_path` | Local directory of the model used for the evidence check. If it differs, two models are held in memory. |
| `extractor_adapter_path` | none | Optional LoRA adapter (a distilled extractor) merged into the extraction model. |
| `checker_adapter_path` | none | Optional LoRA adapter (a trained checker, see "Training the checker") merged into the checking model. |
| `checker_prompt_style` | `chat` | `chat`: the checker prompt goes through the model's chat template (base Qwen3). `plain`: the raw prompt followed by a space and the label, the format `training/train_checker.py` trains on. |
| `device` | `auto` | `auto` (GPU if present), `cuda`, `cuda:0`, `cpu`. |
| `dtype` | `auto` | `auto` = bf16 on GPU and fp32 on CPU; or `bf16`, `fp16`, `fp32`. |
| `max_new_tokens` | 512 | Generation budget for the claim list. |
| `max_context_chars` | 0 | Characters of passage text shown to the extractor. 0 = none, so claims come from the answer only. |
| `max_claims` | 30 | Claims beyond this number are dropped. |
| `max_passages_per_claim` | 0 | 0 = check every passage. N = check only the N passages with the highest word overlap with the claim (faster, may miss evidence). |
| `max_passage_chars` | 3000 | Each passage is cut to this length before checking. |
| `batch_size` | 16 | Claim–passage pairs per forward pass. Lower it if GPU memory runs out. |
| `support_threshold` | 0.6 | A passage supports a claim when P(entailed) is at least this. |
| `contradict_threshold` | 0.6 | A passage contradicts a claim when P(contradicted) is at least this. |
| `max_evidence_per_claim` | 5 | Evidence items kept per claim and per stance. |
| `snippet_sentences` | 2 | Number of consecutive passage sentences returned as the evidence snippet. |

## Resources (measured 2026-12-20, one NVIDIA L40S, bf16, transformers 4.56)

| Model | Peak GPU memory | 1 answer, 2 claims, 3 passages | 1 answer, 2 claims, 20 passages of about 1,000 characters |
|---|---|---|---|
| Qwen3-8B | 17.6 GB | 0.9 s | 2.3 s |
| Qwen3-4B | 9.8 GB | 0.7 s | 1.5 s |

Model loading takes a few seconds and the first call in a process about 8 s more (warm-up). Claim extraction costs about 0.5–1 s per answer; the check costs about 0.03 s per claim–passage pair.
Time grows with claims × passages: a 10-claim answer with 20 passages is roughly 7 s on Qwen3-8B. Process memory (RAM) peaked at 4.9 GB.

**Use Qwen3-8B.** On a 16-pair hand-written probe Qwen3-8B labelled 14 pairs as intended and Qwen3-4B 12; Qwen3-4B called an unrelated passage a contradiction and accepted "metformin cures type 2 diabetes" from a passage about HbA1c reduction. The probe is small, so treat this as a direction, not a benchmark.

## Training the checker

`training/` fine-tunes a LoRA adapter on Qwen3-8B so that the evidence check no longer depends on the untrained model.
Status: the code is complete and was dry-run end to end on a small model; **the real training run has not been done**.
`TRAINING_DATA.md` is the inventory behind the choice of data.

**Data.** Two public, human-labelled sets, downloaded from their authors' repositories:

| Data set | Labels by | License | Used as |
|---|---|---|---|
| [SciFact](https://github.com/allenai/scifact) (train + dev; the test split has no public labels) | Human annotators | Claims: CC BY 4.0. Abstracts: ODC-By 1.0 | Claim + whole cited abstract. SUPPORT → `entailed`, CONTRADICT → `contradicted`; a claim with no evidence, paired with an abstract it cites → `neutral` |
| [HealthVer](https://github.com/sarrouti/HealthVer) (train + dev + test, merged and re-split) | Human annotators | CC BY 4.0 | Claim + evidence sentences. Supports → `entailed`, Refutes → `contradicted`, Neutral → `neutral` |

No label was produced by a closed model. MedNLI (credentialed access) is not used.

**Split.** Rows that share a claim, an abstract or (HealthVer) a search question form one group, and a whole group goes to one side,
so no document is in two splits. HealthVer's official splits could not be kept: 453 of its 465 test evidence texts also occur in its train file.
Only the training split is balanced (the largest class is cut to 1.5× the smallest). With the default seed 13:

| Split | Rows | entailed | contradicted | neutral | SciFact rows | HealthVer rows |
|---|---|---|---|---|---|---|
| train | 10,280 | 3,855 | 2,570 | 3,855 | 859 | 9,421 |
| dev | 1,520 | 509 | 405 | 606 | 127 | 1,393 |
| test | 2,279 | 1,021 | 511 | 747 | 190 | 2,089 |

**Commands** (run from the repository root; the model directory is an example):

```bash
pip install -r requirements.txt -r training/requirements.txt

# 1. download the two data sets (about 14 MB, the only step that needs network access)
bash training/download_data.sh data/raw

# 2. build data/checker/{train,dev,test}.jsonl and split_stats.json
python training/prepare_data.py --raw_dir data/raw --out_dir data/checker

# 3. train; the adapter and train_log.jsonl are written to adapters/checker-qwen3-8b-lora
python training/train_checker.py --config training/config.yaml --set model_path=/models/Qwen3-8B

# 4. compare the untrained model with the student on the test split
python training/eval_checker.py --model_path /models/Qwen3-8B \
    --adapter_path adapters/checker-qwen3-8b-lora \
    --test_file data/checker/test.jsonl --out_dir adapters/checker-qwen3-8b-lora/eval
```

All hyper-parameters are in `training/config.yaml` (LoRA r 16, alpha 32, 2 epochs, learning rate 1e-4, effective batch 16, seed 13);
`--set key=value` overrides one. A quick check that everything runs: add `--set max_steps=6 --set max_train_rows=400 --set max_dev_rows=120` to step 3.
The training sequence is `checker_prompt(claim, evidence) + " " + label` with the loss on the label only, which is exactly what
`checker_prompt_style=plain` scores. Logs are local files; no experiment tracker is used. `data/` and `adapters/` are in `.gitignore`.

**GPU and time.** Not measured yet. One GPU with at least 40 GB should hold Qwen3-8B in bf16 with the default batch of 4 sequences of up to 1,024 tokens;
if memory runs out, set `gradient_checkpointing=true` or lower `batch_size` and raise `grad_accum`. `train_log.jsonl` records the minutes and the peak GPU memory of a run.

To score another labelled file as well, add `--extra_file NAME=PATH` to step 4. It also reads the upstream format, for example
`--extra_file upstream_gpt4o=upstream/data/checker_sft.jsonl` (1,368 pairs labelled by GPT-4o, not by people; 5 `contradicted` rows).

### Results

Not available: the training run has not been done. Step 4 writes this table to `eval_results.md` (accuracy, macro F1, per-class precision / recall / F1, confusion matrices, overall and per data set).

| Model | Test rows | Accuracy | F1 entailed | F1 contradicted | F1 neutral |
|---|---|---|---|---|---|
| Qwen3-8B, untrained (`chat`) | 2,279 | not run | not run | not run | not run |
| Qwen3-8B + LoRA student (`plain`) | 2,279 | not run | not run | not run | not run |

## Using the trained checker

Put the adapter directory (the one holding `adapter_config.json` and `adapter_model.safetensors`) at `adapters/checker-qwen3-8b-lora/`, then:

```bash
python -m checker_pkg --input examples/example_input.json --model_path /models/Qwen3-8B \
    --checker_adapter_path adapters/checker-qwen3-8b-lora --checker_prompt_style plain
```

```python
result = check(question, answer, passages, config={
    "model_path": "/models/Qwen3-8B",
    "checker_adapter_path": "adapters/checker-qwen3-8b-lora",
    "checker_prompt_style": "plain",
})
```

or `CHECKER_ADAPTER_PATH=adapters/checker-qwen3-8b-lora CHECKER_PROMPT_STYLE=plain`. Both settings go together: the adapter was trained on the plain prompt.
With `checker_model_path` unset the adapter is merged into a second copy of the model, so claim extraction keeps using the untrained weights (about twice the GPU memory).
The adapter is not in git. Where the team's copy is stored is still to be decided; once it is, unpack it to the path above.

## Docker

```bash
docker build -t spark-task2-checker .
docker run --rm --gpus all --network none \
    -v /path/to/Qwen3-8B:/models/Qwen3-8B:ro -v /path/to/adapters:/app/adapters:ro -v "$PWD/examples":/io:ro \
    spark-task2-checker --input /io/example_input.json --model_path /models/Qwen3-8B
```

The image holds the code and the Python packages only; the model and the adapter are mounted. The `Dockerfile` has not been built or run yet.

## Tests

```bash
CHECKER_MODEL_PATH=/models/Qwen3-8B python tests/test_smoke.py        # or: pytest -s tests/test_smoke.py
```

Three hand-written examples (every sentence supported; one sentence without evidence; two papers that disagree) plus one rule test that needs no model.
The test blocks every non-loopback socket, so it fails if anything tries to reach the network. To run it with no network interface at all: `unshare -rn python tests/test_smoke.py`.

## Known limits

- By default the evidence check is zero-shot Qwen3. The distilled student of MedicalRagChecker could not be recovered, so `training/` holds code to train a new one (LoRA on Qwen3-8B, SciFact + HealthVer). **That training has not been run yet**: no adapter exists, and the results table below is empty. The code was only dry-run for 6 steps on a 0.5B model to check that it executes.
- No accuracy has been measured on biomedical data; only the smoke test and the 16-pair probe were run.
- Each claim is checked against one passage at a time. A claim that needs two passages combined is labelled `not_enough_evidence`.
- Conflicts are found only for claims that appear in the answer. Two passages that disagree about something the answer does not state are not reported.
- Scores are often close to 0 or 1 (first-token probabilities), so the thresholds change few decisions.
- English only; sentence splitting is rule-based.

## Licenses and disclosures

| Component | What | License |
|---|---|---|
| This repository | Code | MIT (`LICENSE`; provisional) |
| Base model | [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), open weights, used unchanged for claim extraction and as the base of the checker | Apache-2.0 |
| Fine-tuning method | LoRA (r 16, all attention and MLP projections) on Qwen3-8B, supervised on the label token; `training/config.yaml` | — |
| Training data | SciFact claims and annotations | CC BY 4.0 |
| Training data | SciFact abstracts (S2ORC) | ODC-By 1.0 |
| Training data | HealthVer | CC BY 4.0 |
| Prompts | Claim-extraction and checker prompts, taken from [MedicalRagChecker](https://github.com/JoyDajunSpaceCraft/MedicalRagChecker) (see `AUDIT.md`) | No license file in that repository |
| Library | PyTorch | BSD-3-Clause |
| Library | Transformers | Apache-2.0 |
| Library | PEFT | Apache-2.0 |
| Library | PyYAML (training only) | MIT |

No closed-weight model and no external API is used at run time or to label training data. The Hugging Face mirrors of SciFact and HealthVer carry a CC BY-NC 2.0 tag;
the licenses above are the ones stated in the authors' own repositories, which is where `training/download_data.sh` downloads from.
