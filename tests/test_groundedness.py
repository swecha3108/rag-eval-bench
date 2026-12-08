from rag_eval.groundedness import quote_is_valid, score_answer

DOC = "Aspirin lowers fever in adults. It may also reduce the risk of stroke."
CORPUS = {"d1": {"title": "Aspirin", "text": DOC}, "d2": {"title": "Other", "text": "Unrelated text."}}


def test_exact_quote_is_valid():
    assert quote_is_valid("Aspirin lowers fever in adults.", DOC)


def test_case_and_whitespace_are_ignored():
    assert quote_is_valid("aspirin   LOWERS fever\nin adults", DOC)


def test_invented_quote_is_rejected():
    assert not quote_is_valid("Aspirin cures every disease.", DOC)


def test_very_short_quote_is_rejected():
    assert not quote_is_valid("fever", DOC)


def test_score_answer_counts_valid_retrieved_and_gold():
    answer = {"verdict": "SUPPORTED", "evidence": [
        {"doc_id": "d1", "quote": "Aspirin lowers fever in adults."},
        {"doc_id": "d2", "quote": "A sentence that is not in the document."},
    ]}
    scores = score_answer(answer, CORPUS, retrieved_ids=["d1", "d2"], gold={"d1": 1})
    assert scores["evidence_items"] == 2
    assert scores["valid_quotes"] == 1
    assert scores["cited_retrieved"] == 2
    assert scores["cited_gold"] == 1
    assert scores["all_quotes_valid"] is False


def test_verdict_without_evidence_is_flagged():
    flagged = score_answer({"verdict": "SUPPORTED", "evidence": []}, CORPUS, [], {})
    ok = score_answer({"verdict": "NOT_ENOUGH_INFO", "evidence": []}, CORPUS, [], {})
    assert flagged["verdict_without_evidence"] is True
    assert ok["verdict_without_evidence"] is False