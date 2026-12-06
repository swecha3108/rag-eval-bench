import math

import pytest

from rag_eval.metrics import evaluate, ndcg_at_k, recall_at_k, reciprocal_rank


def test_recall_counts_relevant_docs_found_in_top_k():
    assert recall_at_k(["a", "b", "c"], {"b": 1}, 1) == 0.0
    assert recall_at_k(["a", "b", "c"], {"b": 1}, 2) == 1.0
    assert recall_at_k(["a", "b", "c"], {"a": 1, "z": 1}, 3) == 0.5


def test_reciprocal_rank_uses_the_first_relevant_hit():
    assert reciprocal_rank(["a", "b", "c"], {"b": 1}) == 0.5
    assert reciprocal_rank(["a", "b", "c"], {"x": 1}) == 0.0


def test_ndcg_single_relevant_doc_at_rank_two():
    # DCG = 1/log2(3); the ideal DCG = 1/log2(2) = 1
    assert ndcg_at_k(["a", "b", "c"], {"b": 1}) == pytest.approx(1 / math.log2(3))


def test_ndcg_two_relevant_docs_at_ranks_one_and_three():
    # DCG = 1 + 1/log2(4) = 1.5; ideal DCG = 1 + 1/log2(3)
    expected = 1.5 / (1 + 1 / math.log2(3))
    assert ndcg_at_k(["a", "b", "c"], {"a": 1, "c": 1}) == pytest.approx(expected)


def test_perfect_ranking_scores_one():
    assert ndcg_at_k(["a", "b"], {"a": 1, "b": 1}) == pytest.approx(1.0)


def test_evaluate_averages_over_queries_and_counts_missing_as_zero():
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    results = {"q1": ["a", "x"]}  # q2 has no results at all
    scores = evaluate(results, qrels)
    assert scores["Recall@1"] == pytest.approx(0.5)
    assert scores["MRR@10"] == pytest.approx(0.5)
    assert scores["nDCG@10"] == pytest.approx(0.5)