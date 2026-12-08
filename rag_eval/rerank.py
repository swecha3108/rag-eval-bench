"""Cross-encoder reranking on top of any retriever."""

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"


class RerankRetriever:
    def __init__(self, base, corpus: dict, model=None, depth: int = 30, batch_size: int = 32):
        """base: any retriever with .search(query, k).
        Only the top `depth` results are reordered; the rest keep the base order.
        Note: scores of documents beyond `depth` come from the base retriever and
        are not comparable with the reranker scores. Only the ranking matters."""
        self.base = base
        self.corpus = corpus
        self.depth = depth
        self.batch_size = batch_size
        if model is None:
            from sentence_transformers import CrossEncoder
            model = CrossEncoder(MODEL_NAME, max_length=512)
        self.model = model

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        candidates = self.base.search(query, max(k, self.depth))
        head, tail = candidates[:self.depth], candidates[self.depth:]
        pairs = [(query, f"{self.corpus[doc]['title']} {self.corpus[doc]['text']}")
                 for doc, _ in head]
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        reranked = sorted(zip((doc for doc, _ in head), scores),
                          key=lambda item: item[1], reverse=True)
        merged = [(doc, float(score)) for doc, score in reranked] + tail
        return merged[:k]