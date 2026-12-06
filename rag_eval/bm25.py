"""BM25 keyword retrieval baseline."""
import re

import numpy as np
from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    def __init__(self, corpus: dict):
        """corpus: doc_id -> {"title": str, "text": str}"""
        self.doc_ids = list(corpus)
        tokenized = [tokenize(f"{corpus[d]['title']} {corpus[d]['text']}") for d in self.doc_ids]
        self.index = BM25Okapi(tokenized)

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        scores = self.index.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [(self.doc_ids[i], float(scores[i])) for i in top]