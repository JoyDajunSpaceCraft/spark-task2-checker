"""Configuration. Every field can be set three ways (later wins):
environment variable CHECKER_<FIELD_NAME_UPPERCASE>, the `config` dict passed to
`check`, or a CLI flag of the same name."""
import os
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class CheckerConfig:
    # --- models (local directories only; nothing is ever downloaded) ---
    model_path: str = ""                # open-weight chat model used for claim extraction (default: Qwen3)
    checker_model_path: str = ""        # model used for evidence checking; empty = reuse model_path
    extractor_adapter_path: str = ""    # optional LoRA adapter for the extractor (distilled student)
    checker_adapter_path: str = ""      # optional LoRA adapter for the checker (distilled student)
    checker_prompt_style: str = "chat"  # "chat" = chat template (base Qwen3); "plain" = raw upstream prompt (distilled student)
    device: str = "auto"                # "auto", "cuda", "cuda:0", "cpu"
    dtype: str = "auto"                 # "auto" (bf16 on GPU, fp32 on CPU), "bf16", "fp16", "fp32"
    # --- claim extraction ---
    max_new_tokens: int = 512           # generation budget for the claim list
    max_context_chars: int = 0          # characters of passage text shown to the extractor; 0 = none (claims come from the answer only)
    max_claims: int = 30                # claims beyond this number are dropped
    # --- evidence checking ---
    max_passages_per_claim: int = 0     # 0 = check every passage; N = only the N passages with the highest word overlap
    max_passage_chars: int = 3000       # each passage is cut to this many characters before checking
    batch_size: int = 16                # claim-passage pairs per forward pass
    support_threshold: float = 0.6      # a passage supports a claim when P(entailed) >= this
    contradict_threshold: float = 0.6   # a passage contradicts a claim when P(contradicted) >= this
    # --- output ---
    max_evidence_per_claim: int = 5     # evidence items kept per claim and stance
    snippet_sentences: int = 2          # the evidence snippet is this many consecutive sentences of the passage

    @classmethod
    def build(cls, overrides=None):
        vals = {}
        for f in fields(cls):
            env = os.environ.get("CHECKER_" + f.name.upper())
            if env is not None and env != "":
                vals[f.name] = env
        for k, v in (overrides or {}).items():
            if v is None:
                continue
            if k not in {f.name for f in fields(cls)}:
                raise ValueError(f"unknown config key: {k}")
            vals[k] = v
        for f in fields(cls):  # cast strings from the environment / CLI
            if f.name in vals:
                vals[f.name] = f.type(vals[f.name])
        cfg = cls(**vals)
        if not cfg.model_path:
            raise ValueError("model_path is not set (config key model_path, env CHECKER_MODEL_PATH, or --model_path)")
        if cfg.checker_prompt_style not in ("chat", "plain"):
            raise ValueError("checker_prompt_style must be 'chat' or 'plain'")
        return cfg
