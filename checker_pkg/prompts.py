"""Prompts, copied from MedicalRagChecker (eval_student_end2end.py, commit 8747cc9).

The wording is unchanged. The only difference is transport: the claim-extraction
prompt is sent as a system + user chat turn (the upstream script concatenated the
two strings with a blank line for its fine-tuned student), and the
"Retrieved context" block is optional (config max_context_chars, default 0 = omitted).
"""

# --- claim extraction: upstream build_extractor_prompt -----------------------
EXTRACTOR_SYSTEM = (
    "You extract atomic, verifiable claims from a RAG response. "
    "Return a JSON array of strings ONLY. Each claim is a single self-contained sentence without pronouns."
)


def extractor_user(query: str, context: str, response: str) -> str:
    # The "Retrieved context" block is left out when no context is passed (the package default):
    # a base model shown the passages also returns claims that are only in the passages.
    ctx = f"Retrieved context:\n{context}\n\n" if context else ""
    return (
        f"Query:\n{query}\n\n"
        f"{ctx}"
        f"Model response:\n{response}\n\n"
        "Now extract atomic, verifiable claims ONLY from the response."
    )


# --- evidence checking: upstream build_checker_prompt ------------------------
# Upstream label names; mapped to the package's output labels in checker.py.
CHECKER_LABELS = ("entailed", "contradicted", "neutral")


def checker_prompt(claim: str, evidence: str) -> str:
    return (
        "You are a medical fact-checking assistant.\n"
        "Given the CLAIM and EVIDENCE, output exactly one label from {entailed, contradicted, neutral}.\n\n"
        f"CLAIM: {claim}\n\n"
        f"EVIDENCE: {evidence}\n\n"
        "LABEL:"
    )
