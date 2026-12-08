from rag_eval.rerank import RerankRetriever

CORPUS = {d: {"title": d.upper(), "text": f"text of {d}"} for d in "abcd"}


class FakeBase:
    def search(self, query, k=100):
        return [("a", 4.0), ("b", 3.0), ("c", 2.0), ("d", 1.0)][:k]


class FakeCrossEncoder:
    def __init__(self, score_by_doc):
        self.score_by_doc = score_by_doc
        self.pairs_seen = 0

    def predict(self, pairs, **kwargs):
        self.pairs_seen += len(pairs)
        # the document text is "A text of a", so the last word identifies the document
        return [self.score_by_doc[text.split()[-1]] for _, text in pairs]


def make(scores, depth):
    model = FakeCrossEncoder(scores)
    return RerankRetriever(FakeBase(), CORPUS, model=model, depth=depth), model


def test_top_candidates_are_reordered_by_the_reranker():
    retriever, model = make({"a": 0.1, "b": 0.9, "c": 0.5}, depth=3)
    assert [doc for doc, _ in retriever.search("q", k=4)] == ["b", "c", "a", "d"]
    assert model.pairs_seen == 3  # only the top 3 were scored


def test_documents_beyond_the_depth_keep_their_base_order():
    retriever, _ = make({"a": 0.1, "b": 0.9}, depth=2)
    assert [doc for doc, _ in retriever.search("q", k=4)] == ["b", "a", "c", "d"]


def test_k_limits_the_number_of_results():
    retriever, _ = make({"a": 0.1, "b": 0.9, "c": 0.5}, depth=3)
    assert [doc for doc, _ in retriever.search("q", k=2)] == ["b", "c"]