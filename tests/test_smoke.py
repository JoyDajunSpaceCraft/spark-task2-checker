"""Smoke test: three hand-written examples, run with the network blocked.

    CHECKER_MODEL_PATH=/path/to/Qwen3-4B python tests/test_smoke.py      (or: pytest -s tests/test_smoke.py)

Any attempt to open a non-loopback socket raises, so the test fails if anything
tries to reach the internet. test_aggregate_rule needs no model."""
import json
import os
import socket
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

_real_connect = socket.socket.connect


def _blocked_connect(self, address):
    host = address[0] if isinstance(address, tuple) else address
    if isinstance(host, str) and (host.startswith("127.") or host in ("localhost", "::1") or host.startswith("/")):
        return _real_connect(self, address)
    raise RuntimeError(f"network access blocked in smoke test: {address!r}")


socket.socket.connect = _blocked_connect

from checker_pkg import check  # noqa: E402
from checker_pkg.checker import aggregate  # noqa: E402
from checker_pkg.config import CheckerConfig  # noqa: E402

LABELS = {"supported", "contradicted", "not_enough_evidence"}

EX_ALL_SUPPORTED = dict(
    question="What is the effect of metformin on HbA1c in type 2 diabetes, and what are its common side effects?",
    answer="Metformin lowers HbA1c in adults with type 2 diabetes. Gastrointestinal side effects such as diarrhea are common with metformin.",
    passages=[
        {"doc_id": "PMID:101", "text": "In a randomized trial of adults with type 2 diabetes, metformin monotherapy reduced HbA1c by 1.1 percentage points compared with placebo."},
        {"doc_id": "PMID:102", "text": "The most frequently reported adverse events with metformin were gastrointestinal, including diarrhea and nausea, which occurred in about 25% of patients."},
    ])

EX_UNSUPPORTED = dict(
    question="What are the effects of statin therapy?",
    answer="Statin therapy reduces LDL cholesterol. Statin therapy improves hearing in older adults.",
    passages=[
        {"doc_id": "PMID:201", "text": "Statin therapy lowered LDL cholesterol by an average of 38% relative to placebo across the included trials."},
        {"doc_id": "PMID:202", "text": "Each 1 mmol/L reduction in LDL cholesterol with a statin reduced major vascular events by about one fifth."},
    ])

EX_CONFLICT = dict(
    question="Does vitamin D supplementation reduce fracture risk in older adults?",
    answer="Vitamin D supplementation reduces the risk of fractures in older adults.",
    passages=[
        {"doc_id": "PMID:301", "text": "In this randomized trial of adults aged 65 years and older, vitamin D supplementation significantly reduced the incidence of fractures compared with placebo (relative risk 0.78)."},
        {"doc_id": "PMID:302", "text": "Among older adults, vitamin D supplementation did not reduce the risk of fractures compared with placebo (hazard ratio 1.01; 95% CI 0.94 to 1.08)."},
    ])


def _run(ex, name):
    if not os.environ.get("CHECKER_MODEL_PATH"):
        try:
            import pytest
            pytest.skip("set CHECKER_MODEL_PATH to a local model directory")
        except ImportError:
            raise SystemExit("set CHECKER_MODEL_PATH to a local model directory")
    out = check(ex["question"], ex["answer"], ex["passages"])
    print(f"\n===== {name} =====\n" + json.dumps(out, indent=2, ensure_ascii=False))
    json.loads(json.dumps(out))  # JSON-serialisable
    assert set(out) >= {"claims", "conflicts"}
    assert out["claims"], "no claim extracted"
    texts = {p["doc_id"]: p["text"] for p in ex["passages"]}
    for c in out["claims"]:
        assert isinstance(c["claim"], str) and c["claim"]
        assert c["label"] in LABELS
        assert (c["label"] == "not_enough_evidence") == (len(c["evidence"]) == 0)
        for e in c["evidence"]:
            assert e["doc_id"] in texts and e["text"] in texts[e["doc_id"]], "evidence must be a verbatim passage snippet"
    return out


def test_all_supported():
    out = _run(EX_ALL_SUPPORTED, "1. every sentence has evidence")
    assert len(out["claims"]) >= 2
    assert all(c["label"] == "supported" for c in out["claims"])
    assert out["conflicts"] == []


def test_unsupported_sentence():
    out = _run(EX_UNSUPPORTED, "2. one sentence has no evidence")
    hearing = [c for c in out["claims"] if "hearing" in c["claim"].lower()]
    ldl = [c for c in out["claims"] if "ldl" in c["claim"].lower()]
    assert hearing and all(c["label"] == "not_enough_evidence" for c in hearing)
    assert ldl and all(c["label"] == "supported" for c in ldl)


def test_conflicting_literature():
    out = _run(EX_CONFLICT, "3. two papers disagree")
    assert out["conflicts"], "the conflict between PMID:301 and PMID:302 was not reported"
    cf = out["conflicts"][0]
    assert {e["doc_id"] for e in cf["supporting"]} == {"PMID:301"}
    assert {e["doc_id"] for e in cf["contradicting"]} == {"PMID:302"}
    assert out["claims"][cf["claim_index"]]["claim"] == cf["claim"]


def test_aggregate_rule():
    """Label / conflict rule without a model."""
    cfg = CheckerConfig.build({"model_path": "unused"})
    P = lambda d, s, c: {"doc_id": d, "text": "t", "p_supported": s, "p_contradicted": c}
    rec, cf = aggregate("c", [P("A", .9, .05), P("B", .1, .2)], cfg)
    assert rec["label"] == "supported" and cf is None and [e["doc_id"] for e in rec["evidence"]] == ["A"]
    rec, cf = aggregate("c", [P("A", .1, .8), P("B", .1, .2)], cfg)
    assert rec["label"] == "contradicted" and cf is None
    rec, cf = aggregate("c", [P("A", .3, .3)], cfg)
    assert rec["label"] == "not_enough_evidence" and rec["evidence"] == [] and cf is None
    rec, cf = aggregate("c", [P("A", .9, .05), P("B", .05, .8)], cfg)
    assert rec["label"] == "supported" and cf and cf["supporting"][0]["doc_id"] == "A" and cf["contradicting"][0]["doc_id"] == "B"
    rec, cf = aggregate("c", [P("A", .9, .05), P("A", .05, .8)], cfg)
    assert cf is None, "two chunks of the same document are not a conflict between documents"


if __name__ == "__main__":
    tests = [test_aggregate_rule, test_all_supported, test_unsupported_sentence, test_conflicting_literature]
    failed = 0
    for t in tests:
        try:
            t(); print(f"PASS {t.__name__}")
        except AssertionError as e:
            failed += 1; print(f"FAIL {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
