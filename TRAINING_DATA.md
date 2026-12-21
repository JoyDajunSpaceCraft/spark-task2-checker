# TRAINING_DATA — inventory for training the checker

Date: 2026-12-20. Status: inventory done; **decision: SciFact + HealthVer** (sections 3 and 4 below were the proposal; the choice was left to the implementer, who took the recommendation: whole abstracts for SciFact, the upstream GPT-4o file only as an optional extra evaluation set). Nothing has been trained yet.
All counts below were computed from the files themselves unless a row says "from the paper".
No closed API was called.

## 1. Claim–evidence–label data already on this machine

### 1a. Upstream MedicalRagChecker (`upstream/`, commit `8747cc9`)

| File | Rows | entailed | contradicted | neutral | Labelled by |
|---|---|---|---|---|---|
| `upstream/data/checker_sft.jsonl` | 1,368 | 224 | 5 | 1,139 | GPT-4o (the teacher, run outside the repo; see `prepare_distill_data.py` header) |
| `upstream/data/checker_grpo.jsonl` | 1,368 | 224 | 5 | 1,139 | Same file, byte-identical to `checker_sft.jsonl` |

Details of `checker_sft.jsonl`:

- Format: `{"prompt", "label"}`; the prompt is exactly the `checker_prompt` wording followed by `Label:`.
- 1,296 distinct pairs (72 duplicates), built from only **162 distinct claims** and **77 distinct evidence passages**.
- All claims come from 82 questions of one data set (`csiro_val`, MedRedQA: Reddit health questions), answered by Meditron3-8B.
  The header of `prepare_distill_data.py` lists four more sources (LiveQA, MedQuAD, PubMedQA ×2), but their teacher outputs are not in the repo.
- Evidence is cut to 999 characters (median 802).
- Only 5 `contradicted` rows, from 3 distinct claims. A model cannot learn the contradiction class from this file.
- No human-labelled claim–evidence set exists upstream. There is therefore no upstream human evaluation set to run in step 1.

Other upstream files are not claim–evidence data: `data/extractor_sft.jsonl` (82 rows, claim extraction; 67 of them have an empty claim list)
and `medical_data/runs_*/rag_generation_outputs_*.jsonl` (questions, retrieved context, generated answers; no claims, no labels).

### 1b. Other directories on this machine

| Location | What it is | Usable? |
|---|---|---|
| `/vast/hdaqing/yuj49/results/stepgap/.../frozen_rollouts/*/*.jsonl` (6 files, 82–100 questions each) | Multi-hop QA rollouts (HotpotQA, 2WikiMultihopQA) with step labels from GPT-5-mini / GPT-5.4 | No: general domain, closed-model labels, belongs to another project |
| `/ix/hdaqing/yuj49/stepgap/step-checker/preds/nli_only.jsonl` (212 rows) | Predictions of a DeBERTa NLI model on HotpotQA steps | No: model predictions, not labels |
| `~/triage-prepared/mednli-run-*`, `~/triage-p0-work/search_r1_preprocess/pubmedbert-mednli` | Classifiers trained on MedNLI | No: MedNLI needs a PhysioNet credential (excluded by the task) |

No local copy of SciFact, HealthVer, PubHealth or BioNLI was found (searched `/vast`, `/ix`, `/ihome` and the Hugging Face cache).

## 2. Public data sets (candidates)

Licenses were read on 2026-12-20 from each data set's own repository.

| Data set | Source | License (as stated by the authors) | Labelled by | Size | Access |
|---|---|---|---|---|---|
| **SciFact** | github.com/allenai/scifact, `LICENSE.md` | Claims and annotations: **CC BY 4.0**. Abstracts (S2ORC): **ODC-By 1.0** | Human annotators (claims written from citation sentences, evidence and label annotated by experts) | train 809 claims, dev 300 claims, test 300 claims without labels; corpus 5,183 abstracts | Open download |
| **HealthVer** | github.com/sarrouti/HealthVer, `README.md` | **CC BY 4.0** | Human annotators (NLM) | 14,330 claim–evidence pairs: train 10,590, dev 1,917, test 1,823 | Open download |
| **PubHealth** | github.com/neemakot/Health-Fact-Checking | **MIT** | Journalists / fact-checkers (labels come from fact-checking sites) | 11.8K claims (from the paper; not downloaded) | Open download |
| **BioNLI** | github.com/StonyBrookNLP/BioNLI, `README.md` | **CC BY 4.0** | **Not human**: the entailed hypothesis is the original conclusion sentence of an abstract; the contradicted ones are machine-generated perturbations of it | About 40K instances (from the paper; not downloaded) | Open download |
| MedNLI | PhysioNet | Credentialed access | Clinicians | — | **Excluded** (needs an application) |

A license point to know: the Hugging Face copies `allenai/scifact` and `dwadden/healthver_entailment` are tagged **CC BY-NC 2.0** (non-commercial),
while the authors' own repositories say CC BY 4.0. If we use these two sets, download them from the authors' repositories and cite those licenses.

### How each one maps to `{"claim", "evidence", "label"}`

**SciFact** (counted from the download):

| Split | SUPPORT pairs → entailed | CONTRADICT pairs → contradicted | Claims with no evidence → neutral |
|---|---|---|---|
| train | 370 | 194 | 304 |
| dev | 138 | 71 | 112 |

- Evidence is a PubMed-style abstract, the same kind of text as the Task 2 passages. This is the closest match to the task.
- A neutral pair is made by pairing a no-evidence claim with the abstract it cites (the standard SciFact construction).
- The test split has no public labels, so the labelled part is 1,109 claims (about 1,190 pairs).

**HealthVer** (counted from the download):

| Split | Supports → entailed | Refutes → contradicted | Neutral → neutral |
|---|---|---|---|
| train | 3,782 | 2,411 | 4,397 |
| dev | 533 | 391 | 993 |
| test | 671 | 425 | 727 |

- The three labels map one-to-one, and the classes are reasonably balanced.
- Evidence is short: one or two sentences from an abstract (median 190 characters), shorter than a retrieved passage.
- All claims are about COVID-19 (80 search questions).
- **The official splits leak evidence**: 466 of the 475 dev evidence texts and 453 of the 465 test evidence texts also occur in train
  (claims do not overlap). To meet the rule "one document on one side only" the data must be re-split by evidence text or by question; there are 738 distinct evidence texts and 80 questions in total.

**PubHealth**: labels are `true / false / mixture / unproven`, and the "evidence" is a full fact-checking article written about the claim.
`true → entailed` and `false → contradicted` are usable; `mixture` and `unproven` have no clean mapping to `neutral` and would be dropped.
The evidence is journalism, not a scientific abstract, and is much longer than `max_passage_chars` (3,000).

**BioNLI**: two classes only (no neutral), and the contradictions are synthetic. Useful at most as extra contradiction examples; not usable as a test set.

## 3. Recommendation (for your decision)

1. **Train on HealthVer + SciFact**, both human-labelled, both CC BY 4.0, both three-class with the same meaning as the checker labels.
   After re-splitting by document this gives roughly 15,500 pairs in total.
2. **Test set = held-out documents from both**, reported separately per data set. SciFact is the more relevant score (abstract-length evidence);
   HealthVer is larger but COVID-only and short.
3. **Do not use the upstream `checker_sft.jsonl` for training.** It has 5 contradiction rows, 162 claims, and GPT-4o labels on patient-forum questions.
   It could be kept as a small extra evaluation set labelled "GPT-4o labels, not human".
4. **Leave out PubHealth and BioNLI** in the first run: PubHealth's evidence and labels do not match the task format, BioNLI's labels are not human.
   Either can be added later if the contradiction class is weak.

## 4. Questions for you

1. Which data sets do I use? (Recommended: HealthVer + SciFact.)
2. SciFact evidence: the whole abstract (matches what the checker sees at run time) or only the annotated rationale sentences? (Recommended: whole abstract.)
3. May the upstream GPT-4o-labelled file be used as an extra evaluation set, clearly marked as such?
4. Still to fill in from the task text: the shared location for the adapter (`<共享位置>`) and the machine/GPU line. I would train on one L40S or A100 on this cluster.
