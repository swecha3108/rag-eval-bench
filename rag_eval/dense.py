"""Dense (embedding) retrieval."""
from pathlib import Path

import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"
# BGE's model card suggests this prefix for short queries searching passages.
# Documents get no prefix. Check the model card if you change the model.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class DenseRetriever:
    def __init__(self, corpus: dict, model=None, cache_path=None,
                 query_prefix: str = QUERY_PREFIX):
        """corpus: doc_id -> {"title": str, "text": str}.
        model: anything with .encode(); loaded from MODEL_NAME when None.
        cache_path: .npy file where document embeddings are stored between runs."""
        self.doc_ids = list(corpus)
        self.query_prefix = query_prefix
        if model is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(MODEL_NAME)
        self.model = model

        texts = [f"{corpus[d]['title']} {corpus[d]['text']}" for d in self.doc_ids]
        embeddings = None
        if cache_path is not None and Path(cache_path).exists():
            cached = np.load(cache_path)
            if cached.shape[0] == len(texts):
                embeddings = cached
        if embeddings is None:
            embeddings = np.asarray(model.encode(
                texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True))
            if cache_path is not None:
                Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
                np.save(cache_path, embeddings)
        self.embeddings = embeddings

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        vector = np.asarray(self.model.encode(
            [self.query_prefix + query], normalize_embeddings=True))[0]
        scores = self.embeddings @ vector
        top = np.argsort(-scores)[:k]
        return [(self.doc_ids[i], float(scores[i])) for i in top]