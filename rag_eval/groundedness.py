"""Deterministic groundedness checks for generated answers (no LLM judge)."""


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def quote_is_valid(quote: str, doc_text: str) -> bool:
    """True if the quote appears word for word in the document
    (ignoring case and whitespace). Very short quotes do not count."""
    quote_n = normalize(quote)
    return len(quote_n) >= 10 and quote_n in normalize(doc_text)


def score_answer(answer: dict, corpus: dict, retrieved_ids: list, gold: dict) -> dict:
    """answer: {"verdict": str, "evidence": [{"doc_id": str, "quote": str}]}
    gold: doc_id -> relevance score for this claim."""
    evidence = answer["evidence"]
    valid = cited_retrieved = cited_gold = 0
    for item in evidence:
        doc = corpus.get(item["doc_id"])
        if doc is not None and quote_is_valid(item["quote"], f"{doc['title']} {doc['text']}"):
            valid += 1
        if item["doc_id"] in retrieved_ids:
            cited_retrieved += 1
        if gold.get(item["doc_id"], 0) > 0:
            cited_gold += 1
    return {
        "evidence_items": len(evidence),
        "valid_quotes": valid,
        "cited_retrieved": cited_retrieved,
        "cited_gold": cited_gold,
        "all_quotes_valid": valid == len(evidence),
        "verdict_without_evidence": answer["verdict"] != "NOT_ENOUGH_INFO" and not evidence,
    }