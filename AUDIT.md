# AUDIT — external calls in MedicalRagChecker

Audited: `https://github.com/JoyDajunSpaceCraft/MedicalRagChecker`, branch `main`, commit `8747cc9`
(81 tracked files, 28 commits across `main` and `feature/new`). Date: 2026-12-20.
Method: read-through plus grep for HTTP clients, API clients, API keys, model-hub and dataset-hub loaders, and experiment trackers.
Status: `checker_pkg/` is written (2026-12-20). The "Replaced by" column says what the package does instead; section 5 is the summary. The upstream repository was not modified.

## 1. Summary

1. **There is no direct call to a closed-source LLM API (OpenAI, Anthropic, …) in this repository.**
   The GPT-4o / GPT-4.1 teacher that extracted claims and labelled them was run outside this repo (RefChecker / RAGChecker style);
   only its outputs are referenced (`results_text__gpt-4.1-*.json`, paths under `/ocean/...`). The teacher's prompt is therefore **not in the repo**.
2. The only OpenAI-protocol clients point at a **local vLLM server** (`http://127.0.0.1:8000/v1`, key `EMPTY`).
3. **No model weights are in the repo**: no student extractor, no student checker (LoRA adapters or full models), no NLI classifier.
   The scripts expect them under `./runs/...` or `/ocean/projects/med230010p/yji3/...`, which are not tracked.
4. Real network access happens in: BioPortal KG scoring (module missing), corpus building (web scraping + Hugging Face datasets),
   Hugging Face model downloads by name, and Weights & Biases logging in the training scripts.
5. No API key, token or `.env` file is committed in any of the 28 commits (history scanned for `sk-…`, `hf_…` patterns; the only hits for the `sk-` pattern are the URL slug "cask-related-intellectual-disability…" in data files (250 occurrences); no `hf_`, `ghp_`, `AKIA`, `sk-ant-` hit and no quoted key assignment).

## 2. Call sites

### 2a. LLM endpoints (OpenAI-compatible protocol)

| File | Function | What it calls | Needed by the checker? | Replaced by |
|---|---|---|---|---|
| `gen_with_vllm.py` | `main()` (client built at l.482, `client.chat.completions.create` at l.612) | `openai.OpenAI(base_url=--base-url, api_key=--api-key)`; default `http://127.0.0.1:8000/v1`, key `EMPTY`. Generates RAG answers. Points at whatever `--base-url` is given, so it would reach api.openai.com if told to. | No (answer generation is the teammate's part) | Not ported |
| `DistillChecker/evaluate_checker.py` | `run_checker_eval()` (l.129–147) | `requests.post` to `--api_base` + `/chat/completions`; default `http://localhost:8000/v1`, key `EMPTY`. Evaluates a served student checker. | Logic yes (label parsing), transport no | In-process `transformers` inference from a local path; no HTTP |

### 2b. Third-party web APIs

| File | Function | What it calls | Needed? | Replaced by |
|---|---|---|---|---|
| `BioNewK/hybrid_kg_scorer.py` | `HybridKGScorer.__init__()` (l.275–282), `score_claim()` (l.319–330), `main()` | `BioPortalKGScorer(api_key=--bioportal_key, ...)` → NCBO BioPortal REST API. The module `bioportal_kg_scorer` itself is **not in the repo** (import is wrapped in try/except). | No | Not ported (KG scoring dropped) |
| `BioNewK/eval_gt_with_kg.py` | KG-scorer factory (l.348–353), `main()` (l.550–555) | Same BioPortal scorer, `--bioportal_key` | No | Not ported |

### 2c. Web scraping and dataset downloads (corpus building)

| File | Function | What it calls | Needed? | Replaced by |
|---|---|---|---|---|
| `corpus/MedQuAD/download_medquad.py` | `fetch_html()`, `extract_text_pdf()`, module level (l.117, l.185) | `requests.get` on source pages; `load_dataset("lavita/MedQuAD")`; `SentenceTransformer("pritamdeka/S-PubMedBert-MS-MARCO")` | No | Not ported |
| `medical_data/MedQuAD/build_medquad_corpus.py` | `_fetch_html()`, `_extract_from_pdf()`, `build()` | Same three | No | Not ported |
| `medical_data/qa_unify/loaders.py` | `load_pubmedqa()`, `load_medquad()`, `load_liveqa()`, `_maybe_fetch_docs()` | `load_dataset("qiaojin/PubMedQA")`, `load_dataset("lavita/MedQuAD")`, LiveQA dataset; `requests.get` on reference URLs | No | Not ported |
| `medical_data/MedRadQA/build_csiro_corpus.py` | `build_corpus_and_index()` | `SentenceTransformer(EMBED_MODEL_NAME)` by hub name | No | Not ported |
| `medical_data/MedQuAD/medquad_retriever.py` | `MedQuADRetriever.__init__()` | `SentenceTransformer(model_name)` by hub name | No (retrieval is the teammate's part) | Not ported |
| `end2end_drkg_softscore.py` | `build_alias_index()`, `build_relation_index()` | `SentenceTransformer("cambridgeltl/SapBERT-from-PubMedBERT-fulltext")` by hub name | No | Not ported |

### 2d. Model loading that downloads from the Hugging Face Hub if given a name instead of a path

| File | Function | Needed? | Replaced by |
|---|---|---|---|
| `eval_student_end2end.py` | `load_extractor_model()`, `load_checker_model()` (`AutoTokenizer` / `AutoModelForCausalLM` / `PeftModel.from_pretrained`, `trust_remote_code=True`) | **Yes — this is the code path to port** | Same loaders with `local_files_only=True`, `HF_HUB_OFFLINE=1`, `trust_remote_code=False`; paths come from config |
| `eval_student_models.py` | `evaluate_checker()`, `evaluate_extractor()` | Partly (prompt and label parsing) | As above |
| `DistillChecker/grpo_nli_runner.py` | `main()` | No | Not ported |
| `DistillChecker/train_checker_sft.py`, `train_checker_grpo.py`, `train_biomed_entailment.py` (default `microsoft/deberta-v3-base`), `DistillExtractor/train_extractor_sft.py` | `main()` | No (training is out of scope) | Not ported |

### 2e. Experiment tracking

| File | Function | What it calls | Replaced by |
|---|---|---|---|
| `DistillChecker/train_checker_grpo.py` | `main()` (`wandb.init` l.198, `wandb.log` l.483/506) | Weights & Biases cloud | Not ported |
| `DistillChecker/train_checker_sft.py` | `main()` (`report_to="wandb"`) | Weights & Biases cloud | Not ported |
| `DistillExtractor/train_extractor_sft.py` | `main()` (`report_to="wandb"`) | Weights & Biases cloud | Not ported |

### 2f. No external calls found

`prepare_distill_data.py`, `balance_checker_data.py`, `batch_eval_students.py` (only `subprocess` to local scripts), `kg_fusion_posthoc.py`,
`KG_eval/*`, `DistillChecker/reward_checker.py`, `medical_data/make_rag_inputs_v3.py`, `medical_data/qa_unify/datasets_csiro.py`, `schema.py`.

## 3. What the checker package would reuse

| Piece | Source in repo | Note |
|---|---|---|
| Claim-extraction prompt | `eval_student_end2end.py::build_extractor_prompt` (query + context + response → JSON array of claim strings) | Closest thing to the teacher prompt that exists in the repo. Two other variants exist: triples (`prepare_distill_data.py::to_extractor_example`) and "research assistant" (`data/extractor_sft.jsonl`). |
| Claim–evidence prompt | `eval_student_end2end.py::build_checker_prompt` (labels `entailed / contradicted / neutral`) | Map to `supported / contradicted / not_enough_evidence`. |
| Label scoring | `eval_student_end2end.py::score_label_logprob`, `predict_nli_probs` | Log-probability of each label string; gives per-passage probabilities, which is what conflict detection needs. |
| Output parsing | `safe_json_list`, `normalize_label` | — |

## 4. Points found during the audit and how they were settled

1. **Student checker weights are not in the repo.** Evidence checking therefore runs zero-shot on the same local Qwen3 model with the upstream checker prompt.
   The student path is kept as configuration (`checker_model_path`, `checker_adapter_path`, `checker_prompt_style=plain`). Nothing was trained.
2. **The original GPT claim-extraction prompt is not in the repo** (the teacher ran elsewhere). The package uses `build_extractor_prompt`, wording unchanged.
3. Imported but missing upstream: `bioportal_kg_scorer` (BioNewK), `run_rag_pipeline.py` (named in the upstream README). Neither is needed for the checker.

## 5. What `checker_pkg/` contains

| Upstream | In `checker_pkg/` | Change |
|---|---|---|
| `build_extractor_prompt` | `prompts.py` (`EXTRACTOR_SYSTEM`, `extractor_user`) | Same wording. Sent through the model's chat template as system + user. The "Retrieved context" block is omitted by default (`max_context_chars=0`): with the passages in the prompt, base Qwen3 also returned claims found only in the passages. |
| `build_checker_prompt` | `prompts.py` (`checker_prompt`) | Same wording, sent as one user turn (`chat`) or raw (`plain`). Labels `entailed / contradicted / neutral` map to `supported / contradicted / not_enough_evidence`. |
| `score_label_logprob`, `predict_nli_probs` | `backend.py` (`LocalModel.label_probs`) | Same quantity (probability of each label after the prompt). Batched, one forward pass per pair using the first label token; falls back to the full label string if two labels share a first token. |
| `safe_json_list` | `checker.py` (`parse_claims`) | Same, plus removal of list markers in the line fallback. |
| `load_extractor_model`, `load_checker_model` | `backend.py` (`LocalModel`) | `local_files_only=True`, `trust_remote_code=False`, `HF_HUB_OFFLINE=1`; path must be a local directory. |
| `requests.post` to a served checker (`DistillChecker/evaluate_checker.py`) | — | Not used; inference is in-process. |
| Threshold 0.6 (`compute_metrics`) | `config.py` (`support_threshold`, `contradict_threshold`) | Same default. |

New in the package (not upstream): per-passage evidence snippets, conflict detection across documents, the answer-sentence pointer, the CLI.

External calls in `checker_pkg/`: none. It imports `torch`, `transformers` and, only when an adapter path is set, `peft`. No `openai`, `requests`, `wandb`, `datasets` or `sentence_transformers` import.
