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
pip install -r requirements.txt        # torch>=2.3, transformers>=4.51 (Qwen3 needs 4.51+)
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
| `extractor_adapter_path` | none | Optional LoRA adapter (a distilled extractor) merged into the extraction model. Needs `peft`. |
| `checker_adapter_path` | none | Optional LoRA adapter (a distilled checker) merged into the checking model. Needs `peft`. |
| `checker_prompt_style` | `chat` | `chat`: the checker prompt goes through the model's chat template (base Qwen3). `plain`: the raw prompt followed by the label, the format the MedicalRagChecker students were trained on. |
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

## Tests

```bash
CHECKER_MODEL_PATH=/models/Qwen3-8B python tests/test_smoke.py        # or: pytest -s tests/test_smoke.py
```

Three hand-written examples (every sentence supported; one sentence without evidence; two papers that disagree) plus one rule test that needs no model.
The test blocks every non-loopback socket, so it fails if anything tries to reach the network. To run it with no network interface at all: `unshare -rn python tests/test_smoke.py`.

## Known limits

- The evidence check is zero-shot Qwen3. The distilled student checker of MedicalRagChecker is not in that repository; when its weights are available, set `checker_model_path` / `checker_adapter_path` and `checker_prompt_style=plain`.
- No accuracy has been measured on biomedical data; only the smoke test and the 16-pair probe were run.
- Each claim is checked against one passage at a time. A claim that needs two passages combined is labelled `not_enough_evidence`.
- Conflicts are found only for claims that appear in the answer. Two passages that disagree about something the answer does not state are not reported.
- Scores are often close to 0 or 1 (first-token probabilities), so the thresholds change few decisions.
- English only; sentence splitting is rule-based.
