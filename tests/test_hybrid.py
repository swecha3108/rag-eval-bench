import pytest

from rag_eval.hybrid import HybridRetriever, reciprocal_rank_fusion


def test_rrf_scores_follow_the_formula():
    fused = dict(reciprocal_rank_fusion([["a", "b"], ["a", "c"]], k=60))
    assert fused["a"] == pytest.approx(2 / 61)   # rank 1 in both lists
    assert fused["b"] == pytest.approx(1 / 62)   # rank 2 in one list
    assert fused["c"] == pytest.approx(1 / 62)


class Fixed:
    def __init__(self, ids):
        self.ids = ids

    def search(self, query, k=100):
        return [(doc, 1.0) for doc in self.ids][:k]


def test_hybrid_keeps_documents_found_by_either_retriever():
    hybrid = HybridRetriever([Fixed(["a", "b"]), Fixed(["c", "a"])], depth=10)
    ranked = [doc for doc, _ in hybrid.search("anything", k=10)]
    assert set(ranked) == {"a", "b", "c"}
    assert ranked[0] == "a"  # the only document both retrievers returned