"""Retrieval metrics, implemented directly so every number can be checked by hand.

ranked:   list of doc ids, best first
relevant: dict doc_id -> relevance score (only scores above 0 count as relevant)
"""
import math


def recall_at_k(ranked: list, relevant: dict, k: int) -> float:
    wanted = {doc for doc, score in relevant.items() if score > 0}
    if not wanted:
        return 0.0
    return len(wanted & set(ranked[:k])) / len(wanted)


def reciprocal_rank(ranked: list, relevant: dict, k: int = 10) -> float:
    for rank, doc in enumerate(ranked[:k], start=1):
        if relevant.get(doc, 0) > 0:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: list, relevant: dict, k: int = 10) -> float:
    dcg = sum(
        relevant[doc] / math.log2(rank + 1)
        for rank, doc in enumerate(ranked[:k], start=1)
        if relevant.get(doc, 0) > 0
    )
    ideal = sorted((s for s in relevant.values() if s > 0), reverse=True)[:k]
    idcg = sum(score / math.log2(rank + 1) for rank, score in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0


def evaluate(results: dict, qrels: dict, recall_ks=(1, 5, 10, 100)) -> dict:
    """Average the metrics over every query in qrels.
    results: query_id -> ranked doc ids. A query missing from results scores 0."""
    totals = {f"Recall@{k}": 0.0 for k in recall_ks}
    totals["MRR@10"] = 0.0
    totals["nDCG@10"] = 0.0
    for qid, relevant in qrels.items():
        ranked = results.get(qid, [])
        for k in recall_ks:
            totals[f"Recall@{k}"] += recall_at_k(ranked, relevant, k)
        totals["MRR@10"] += reciprocal_rank(ranked, relevant, 10)
        totals["nDCG@10"] += ndcg_at_k(ranked, relevant, 10)
    count = len(qrels)
    return {name: value / count for name, value in totals.items()}