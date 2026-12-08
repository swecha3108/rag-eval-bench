"""Evaluate a retrieval method on SciFact and save the metrics.
Usage: python -m rag_eval.run_eval --method bm25|dense|hybrid|<method>_rerank"""
import argparse
import json
import sys
import time
from pathlib import Path

from rag_eval.data import DATA_DIR, load_scifact
from rag_eval.metrics import evaluate, ndcg_at_k

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
EMBEDDING_CACHE = DATA_DIR / "embeddings_bge-small-en-v1.5.npy"


def build_retriever(method: str, corpus: dict, rerank_depth: int):
    if method.endswith("_rerank"):
        from rag_eval.rerank import RerankRetriever
        base = build_retriever(method[: -len("_rerank")], corpus, rerank_depth)
        return RerankRetriever(base, corpus, depth=rerank_depth)
    if method == "bm25":
        from rag_eval.bm25 import BM25Retriever
        return BM25Retriever(corpus)
    if method == "dense":
        from rag_eval.dense import DenseRetriever
        return DenseRetriever(corpus, cache_path=EMBEDDING_CACHE)
    if method == "hybrid":
        from rag_eval.bm25 import BM25Retriever
        from rag_eval.dense import DenseRetriever
        from rag_eval.hybrid import HybridRetriever
        return HybridRetriever([BM25Retriever(corpus),
                                DenseRetriever(corpus, cache_path=EMBEDDING_CACHE)])
    raise SystemExit(f"Unknown method: {method}")


def main(method: str, top_k: int, rerank_depth: int):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    corpus, queries, qrels = load_scifact("test")
    print(f"Method: {method}   documents: {len(corpus)}   queries: {len(queries)}")

    start = time.time()
    retriever = build_retriever(method, corpus, rerank_depth)
    build_seconds = time.time() - start

    results, latencies = {}, []
    for number, (qid, text) in enumerate(queries.items(), start=1):
        started = time.time()
        hits = retriever.search(text, top_k)
        latencies.append(time.time() - started)
        results[qid] = [doc_id for doc_id, _ in hits]
        if number % 50 == 0:
            print(f"  {number}/{len(queries)} queries done")

    metrics = evaluate(results, qrels)
    per_query = {qid: round(ndcg_at_k(results[qid], qrels[qid], 10), 4) for qid in queries}
    avg_ms = 1000 * sum(latencies) / len(latencies)

    print("\n" + "=" * 40)
    for name, value in metrics.items():
        print(f"{name:<12}{value:.4f}")
    print(f"\nIndex build: {build_seconds:.1f}s   average query: {avg_ms:.1f} ms")
    print("(Index build for dense and hybrid is only meaningful on the first run, "
          "before embeddings are cached.)")

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"{method}.json"
    out_path.write_text(json.dumps({
        "method": method,
        "dataset": "BEIR SciFact (test split)",
        "documents": len(corpus),
        "queries": len(queries),
        "rerank_depth": rerank_depth if method.endswith("_rerank") else None,
        "metrics": {name: round(value, 4) for name, value in metrics.items()},
        "index_build_s": round(build_seconds, 2),
        "avg_query_ms": round(avg_ms, 2),
        "per_query_ndcg10": per_query,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="bm25")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--rerank-depth", type=int, default=30)
    args = parser.parse_args()
    main(args.method, args.top_k, args.rerank_depth)