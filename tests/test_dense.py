import re

import numpy as np

from rag_eval.dense import DenseRetriever

VOCAB = ["aspirin", "fever", "water", "boils", "banana", "potassium"]
CORPUS = {
    "d1": {"title": "Aspirin", "text": "Aspirin lowers fever."},
    "d2": {"title": "Boiling", "text": "Water boils at 100 degrees."},
    "d3": {"title": "Fruit", "text": "Bananas are rich in potassium."},
}


class FakeModel:
    """Bag-of-words vectors over a tiny vocabulary, normalised to length 1."""

    def __init__(self):
        self.calls = 0

    def encode(self, texts, **kwargs):
        self.calls += 1
        rows = []
        for text in texts:
            words = set(re.findall(r"[a-z]+", text.lower()))
            vector = np.array([1.0 if w in words else 0.0 for w in VOCAB])
            norm = np.linalg.norm(vector)
            rows.append(vector / norm if norm else vector)
        return np.array(rows)


def test_relevant_document_ranks_first():
    retriever = DenseRetriever(CORPUS, model=FakeModel())
    hits = retriever.search("does aspirin reduce fever", k=2)
    assert hits[0][0] == "d1"
    assert len(hits) == 2


def test_embeddings_are_cached_between_instances(tmp_path):
    cache = tmp_path / "emb.npy"
    DenseRetriever(CORPUS, model=FakeModel(), cache_path=cache)
    second = FakeModel()
    retriever = DenseRetriever(CORPUS, model=second, cache_path=cache)
    assert second.calls == 0  # corpus was read from the cache, not re-encoded
    assert retriever.search("water boils", k=1)[0][0] == "d2"