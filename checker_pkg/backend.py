"""Local, in-process model access. No HTTP client, no hub download: models load
from a directory with local_files_only=True and trust_remote_code=False."""
import os
import re

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_MODELS = {}
_THINK = re.compile(r"<think>.*?</think>", re.S)


def get_model(path, adapter="", device="auto", dtype="auto"):
    key = (os.path.abspath(path), os.path.abspath(adapter) if adapter else "", device, dtype)
    if key not in _MODELS:
        _MODELS[key] = LocalModel(path, adapter, device, dtype)
    return _MODELS[key]


class LocalModel:
    def __init__(self, path, adapter, device, dtype):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not os.path.isdir(path):
            raise FileNotFoundError(f"model directory not found: {path} (models are loaded from local paths only)")
        if adapter and not os.path.isdir(adapter):
            raise FileNotFoundError(f"adapter directory not found: {adapter}")
        self.torch = torch
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        on_gpu = self.device.startswith("cuda")
        tdtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32,
                  "auto": torch.bfloat16 if on_gpu else torch.float32}[dtype]
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"  # last position = next-token position for every row of a batch
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=tdtype, local_files_only=True, trust_remote_code=False)
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter, local_files_only=True).merge_and_unload()
        self.model = model.to(self.device).eval()

    # -- prompt rendering ---------------------------------------------------
    def chat(self, messages):
        """Render chat messages to text. Qwen3 'thinking' is switched off (shorter and faster output)."""
        if not getattr(self.tok, "chat_template", None):
            return "\n\n".join(m["content"] for m in messages)
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def _encode(self, texts, special):
        return self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=special).to(self.device)

    # -- generation ---------------------------------------------------------
    def generate(self, text, max_new_tokens, special=False):
        torch = self.torch
        enc = self._encode([text], special)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None,
                                      pad_token_id=self.tok.pad_token_id)
        txt = self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return _THINK.sub("", txt).strip()

    # -- label probabilities ------------------------------------------------
    def label_probs(self, texts, labels, label_prefix="", special=False, batch_size=16):
        """P(label | prompt) for each prompt, renormalised over `labels`.

        Same idea as upstream score_label_logprob (log-probability of the label
        string after the prompt). When the labels start with different tokens,
        one forward pass per prompt is enough: the first token decides."""
        torch = self.torch
        first = [self.tok(label_prefix + lab, add_special_tokens=False).input_ids[0] for lab in labels]
        if len(set(first)) != len(labels):
            return [self._label_probs_full(t, labels, label_prefix, special) for t in texts]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [None] * len(texts)
        ids = torch.tensor(first, device=self.device)
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            enc = self._encode([texts[i] for i in idx], special)
            with torch.no_grad():
                logits = self.model(**enc).logits[:, -1, :].float()
            probs = torch.softmax(torch.log_softmax(logits, dim=-1)[:, ids], dim=-1).tolist()
            for i, p in zip(idx, probs):
                out[i] = dict(zip(labels, p))
        return out

    def _label_probs_full(self, text, labels, label_prefix, special):
        torch = self.torch
        p_ids = self.tok(text, return_tensors="pt", add_special_tokens=special).input_ids.to(self.device)
        lps = []
        for lab in labels:
            l_ids = self.tok(label_prefix + lab, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
            full = torch.cat([p_ids, l_ids], dim=1)
            with torch.no_grad():
                lp = torch.log_softmax(self.model(input_ids=full).logits[0].float(), dim=-1)
            n = l_ids.shape[1]; start = full.shape[1] - n
            lps.append(sum(lp[start + i - 1, full[0, start + i]].item() for i in range(n)))
        return dict(zip(labels, torch.softmax(torch.tensor(lps), dim=0).tolist()))
