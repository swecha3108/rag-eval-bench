"""Hybrid retrieval: fuse several rankings with reciprocal rank fusion (RRF)."""


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Score each document by the sum of 1 / (k + rank) over every ranking it appears in."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class HybridRetriever:
    def __init__(self, retrievers: list, depth: int = 100, rrf_k: int = 60):
        self.retrievers = retrievers
        self.depth = depth
        self.rrf_k = rrf_k

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        rankings = [[doc for doc, _ in r.search(query, self.depth)] for r in self.retrievers]
        return reciprocal_rank_fusion(rankings, self.rrf_k)[:k]