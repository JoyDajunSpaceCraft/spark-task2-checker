"""check(question, answer, passages) -> dict.  See README.md for the format."""
import json
import re
import time

from . import prompts
from .config import CheckerConfig

SUPPORTED, CONTRADICTED, NEE = "supported", "contradicted", "not_enough_evidence"
_WORD = re.compile(r"[a-z0-9]+")
_SENT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9(\[\"'])")
_STOP = set("a an the of in on at to for and or but with without by from as is are was were be been being this that these "
            "those it its their his her than then not no do does did can may might will would should could have has had "
            "which who whom what when where how also such into about over under between among more most less".split())


# ---------------------------------------------------------------- text helpers
def _tokens(s):
    return [w for w in _WORD.findall((s or "").lower()) if w not in _STOP]


def _sentences(text):
    """[(start, end)] character spans of the sentences of `text`."""
    spans, start = [], 0
    for m in _SENT.finditer(text):
        if text[start:m.start()].strip():
            spans.append((start, m.start()))
        start = m.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


def _overlap(claim_tokens, text):
    if not claim_tokens:
        return 0.0
    t = set(_tokens(text))
    return sum(w in t for w in claim_tokens) / len(claim_tokens)


def _snippet(claim, passage, n_sent):
    """The n_sent consecutive sentences of `passage` that share most words with the claim (verbatim substring)."""
    spans = _sentences(passage)
    if len(spans) <= n_sent:
        return passage.strip()
    ct = set(_tokens(claim))
    best, best_score = (spans[0][0], spans[min(n_sent, len(spans)) - 1][1]), -1.0
    for i in range(len(spans) - n_sent + 1):
        a, b = spans[i][0], spans[i + n_sent - 1][1]
        score = _overlap(ct, passage[a:b])
        if score > best_score:
            best, best_score = (a, b), score
    return passage[best[0]:best[1]].strip()


def parse_claims(text):
    """Upstream safe_json_list: JSON array of strings, else one claim per line."""
    t = (text or "").strip()
    l, r = t.find("["), t.rfind("]")
    if l != -1 and r > l:
        try:
            arr = json.loads(t[l:r + 1])
            return [str(x).strip() for x in arr if isinstance(x, (str, int, float)) and str(x).strip()]
        except Exception:
            pass
    out = []
    for line in t.split("\n"):
        line = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line).strip().strip('",').strip()
        if line and line not in ("[", "]", "```", "```json"):
            out.append(line)
    return out


# ---------------------------------------------------------------- aggregation
def aggregate(claim, per_passage, cfg):
    """per_passage: [{doc_id, text, p_supported, p_contradicted}] -> (claim record, conflict or None).

    A passage supports the claim when P(entailed) >= support_threshold and
    contradicts it when P(contradicted) >= contradict_threshold. A conflict is
    a claim with a supporting passage and a contradicting passage from two
    different doc_ids."""
    sup = sorted((p for p in per_passage if p["p_supported"] >= cfg.support_threshold),
                 key=lambda p: -p["p_supported"])
    con = sorted((p for p in per_passage if p["p_contradicted"] >= cfg.contradict_threshold and p not in sup),
                 key=lambda p: -p["p_contradicted"])

    def ev(p, stance):
        return {"doc_id": p["doc_id"], "text": p["text"], "stance": stance,
                "score": round(p["p_supported" if stance == "supports" else "p_contradicted"], 4)}

    sup_ev = [ev(p, "supports") for p in sup[:cfg.max_evidence_per_claim]]
    con_ev = [ev(p, "contradicts") for p in con[:cfg.max_evidence_per_claim]]
    if sup and (not con or sup[0]["p_supported"] >= con[0]["p_contradicted"]):
        label = SUPPORTED
    elif con:
        label = CONTRADICTED
    else:
        label = NEE
    rec = {"claim": claim, "label": label, "evidence": sup_ev + con_ev if label != CONTRADICTED else con_ev + sup_ev}
    conflict = None
    if sup and con and len({p["doc_id"] for p in sup} | {p["doc_id"] for p in con}) > 1:
        conflict = {"claim": claim,
                    "supporting": [{k: e[k] for k in ("doc_id", "text", "score")} for e in sup_ev],
                    "contradicting": [{k: e[k] for k in ("doc_id", "text", "score")} for e in con_ev]}
    return rec, conflict


# ---------------------------------------------------------------- main entry
def check(question, answer, passages, config=None):
    """Split `answer` into claims and check each claim against `passages`.

    question: str
    answer:   str
    passages: list of {"doc_id": str, "text": str}
    config:   optional dict of CheckerConfig fields (see README.md)

    Returns a JSON-serialisable dict:
      {"claims":    [{"claim", "label", "evidence": [{"doc_id", "text", "stance", "score"}], "answer_sentence"}],
       "conflicts": [{"claim_index", "claim", "supporting": [...], "contradicting": [...]}],
       "meta":      {...}}
    label is one of: supported / contradicted / not_enough_evidence.
    """
    from .backend import get_model

    cfg = CheckerConfig.build(config)
    if not isinstance(question, str) or not isinstance(answer, str):
        raise TypeError("question and answer must be strings")
    psgs = []
    for i, p in enumerate(passages or []):
        if not isinstance(p, dict) or "doc_id" not in p or "text" not in p:
            raise ValueError(f"passages[{i}] must be a dict with 'doc_id' and 'text'")
        if str(p["text"]).strip():
            psgs.append({"doc_id": str(p["doc_id"]), "text": str(p["text"])})
    t0 = time.time()
    result = {"claims": [], "conflicts": [], "meta": {"n_passages": len(psgs)}}
    if not answer.strip():
        result["meta"].update(n_claims=0, seconds=0.0)
        return result

    # 1. claim extraction (local model, upstream prompt)
    ext = get_model(cfg.model_path, cfg.extractor_adapter_path, cfg.device, cfg.dtype)
    context = " ".join(p["text"] for p in psgs)[:cfg.max_context_chars]
    prompt = ext.chat([{"role": "system", "content": prompts.EXTRACTOR_SYSTEM},
                       {"role": "user", "content": prompts.extractor_user(question, context, answer)}])
    raw = ext.generate(prompt, cfg.max_new_tokens)
    claims, seen = [], set()
    for c in parse_claims(raw):
        if c.lower() not in seen:
            seen.add(c.lower()); claims.append(c)
    claims = claims[:cfg.max_claims]
    t1 = time.time()

    # 2. evidence checking: every claim against every (selected) passage
    chk = get_model(cfg.checker_model_path or cfg.model_path, cfg.checker_adapter_path, cfg.device, cfg.dtype)
    pairs = []
    for ci, claim in enumerate(claims):
        idx = list(range(len(psgs)))
        if cfg.max_passages_per_claim and len(idx) > cfg.max_passages_per_claim:
            ct = set(_tokens(claim))
            idx = sorted(idx, key=lambda j: -_overlap(ct, psgs[j]["text"]))[:cfg.max_passages_per_claim]
        pairs += [(ci, j) for j in idx]
    texts = [prompts.checker_prompt(claims[ci], psgs[j]["text"][:cfg.max_passage_chars]) for ci, j in pairs]
    if cfg.checker_prompt_style == "chat":
        texts = [chk.chat([{"role": "user", "content": t}]) for t in texts]
        probs = chk.label_probs(texts, prompts.CHECKER_LABELS, "", False, cfg.batch_size)
    else:  # raw upstream prompt + " label", as the distilled student was trained
        probs = chk.label_probs(texts, prompts.CHECKER_LABELS, " ", True, cfg.batch_size)

    per_claim = [[] for _ in claims]
    for (ci, j), p in zip(pairs, probs):
        per_claim[ci].append({"doc_id": psgs[j]["doc_id"],
                              "text": _snippet(claims[ci], psgs[j]["text"][:cfg.max_passage_chars], cfg.snippet_sentences),
                              "p_supported": p["entailed"], "p_contradicted": p["contradicted"]})

    # 3. labels, evidence, conflicts
    sents = [answer[a:b] for a, b in _sentences(answer)]
    for ci, claim in enumerate(claims):
        rec, conflict = aggregate(claim, per_claim[ci], cfg)
        ct = set(_tokens(claim))
        if sents:
            si = max(range(len(sents)), key=lambda k: _overlap(ct, sents[k]))
            rec["answer_sentence"] = {"index": si, "text": sents[si].strip()}
        else:
            rec["answer_sentence"] = None
        result["claims"].append(rec)
        if conflict:
            result["conflicts"].append({"claim_index": ci, **conflict})
    result["meta"].update(n_claims=len(claims), n_pairs_checked=len(pairs),
                          seconds_extract=round(t1 - t0, 2), seconds_check=round(time.time() - t1, 2),
                          seconds=round(time.time() - t0, 2))
    return result
