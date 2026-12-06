from rag_eval.bm25 import BM25Retriever, tokenize

CORPUS = {
    "d1": {"title": "Aspirin", "text": "Aspirin lowers fever."},
    "d2": {"title": "Boiling", "text": "Water boils at 100 degrees."},
    "d3": {"title": "Fruit", "text": "Bananas are rich in potassium."},
    "d4": {"title": "Sky", "text": "The sky appears blue."},
}


def test_tokenize_lowercases_and_splits():
    assert tokenize("Aspirin, 100% FEVER!") == ["aspirin", "100", "fever"]


def test_matching_document_ranks_first():
    hits = BM25Retriever(CORPUS).search("does aspirin reduce fever", k=3)
    assert hits[0][0] == "d1"
    assert len(hits) == 3


def test_scores_are_sorted_best_first():
    hits = BM25Retriever(CORPUS).search("water boils", k=4)
    scores = [score for _, score in hits]
    assert scores == sorted(scores, reverse=True)