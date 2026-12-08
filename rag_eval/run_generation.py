"""Run claim verification with retrieved context and score its groundedness.
Each claim is cached in data/ as soon as it finishes, so an interrupted run can
be resumed by running the same command again.
Usage: python -m rag_eval.run_generation --n 60"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

from rag_eval.data import DATA_DIR, load_scifact
from rag_eval.dense import DenseRetriever
from rag_eval.generate import DEFAULT_MODEL, answer_claim
from rag_eval.groundedness import quote_is_valid, score_answer
from rag_eval.run_eval import EMBEDDING_CACHE

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
TOP_K = 5
PAUSE_SECONDS = 2
MAX_CONSECUTIVE_ERRORS = 5


def pct(part: int, whole: int) -> str:
    return f"{part}/{whole} ({100 * part / whole:.0f}%)" if whole else "n/a"


def cache_path(model: str) -> Path:
    return DATA_DIR / f"generation_cache_{model.replace('/', '_')}.jsonl"


def load_cache(path: Path) -> dict:
    cached = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                cached[row["query_id"]] = row
    return cached


def summarize(details: list, corpus: dict, model: str, requested: int, complete: bool):
    label = "COMPLETE" if complete else "PARTIAL"
    print("\n" + "=" * 50)
    print(f"{label}   model: {model}   scored claims: {len(details)} of {requested}")
    if not details:
        return
    n_ok = len(details)
    verdicts = {}
    for r in details:
        verdicts[r["verdict"]] = verdicts.get(r["verdict"], 0) + 1
    print("Verdicts:", verdicts)

    items = sum(r["evidence_items"] for r in details)
    print(f"\nEvidence quotes: {items}")
    print("  verbatim in the cited document:", pct(sum(r["valid_quotes"] for r in details), items))
    print("  cited document was among the retrieved top 5:",
          pct(sum(r["cited_retrieved"] for r in details), items))
    print("  cited document is gold-relevant:", pct(sum(r["cited_gold"] for r in details), items))
    print("Answers where every quote is valid:", pct(sum(r["all_quotes_valid"] for r in details), n_ok))
    print("SUPPORTED/CONTRADICTED without any evidence:",
          pct(sum(r["verdict_without_evidence"] for r in details), n_ok))

    print("\nAbstention (NOT_ENOUGH_INFO rate):")
    for text, flag in (("gold evidence IS in the retrieved top 5", True),
                       ("gold evidence is NOT in the retrieved top 5", False)):
        group = [r for r in details if r["gold_in_top5"] == flag]
        nei = sum(r["verdict"] == "NOT_ENOUGH_INFO" for r in group)
        print(f"  {text}: {pct(nei, len(group))}")

    latencies = [r["latency_s"] for r in details if r["latency_s"]]
    tokens = [r["tokens"] for r in details if r["tokens"]]
    if latencies:
        print(f"\nAverage latency of the successful call: {sum(latencies) / len(latencies):.1f}s "
              "(excludes waiting between retries)")
    if tokens:
        print(f"Average tokens per claim: {sum(tokens) / len(tokens):.0f}")

    print("\nExamples of quotes that were NOT verbatim:")
    shown = 0
    for d in details:
        for e in d["evidence"]:
            doc = corpus.get(e["doc_id"])
            if doc is None or not quote_is_valid(e["quote"], f"{doc['title']} {doc['text']}"):
                print(f"  claim {d['query_id']}, doc {e['doc_id']}: {e['quote'][:120]!r}")
                shown += 1
                if shown == 5:
                    break
        if shown == 5:
            break
    if shown == 0:
        print("  none")

    if complete:
        public = [{k: v for k, v in d.items() if k not in ("claim", "evidence")} for d in details]
        RESULTS_DIR.mkdir(exist_ok=True)
        (RESULTS_DIR / "generation.json").write_text(json.dumps(
            {"model": model, "retrieval": f"dense top-{TOP_K}", "claims": n_ok,
             "records": public}, indent=2), encoding="utf-8")
        print("\nSaved results/generation.json (ids and counts only, no dataset text)")
    else:
        print("\nNot saved to results/: the run is incomplete. Run the same command again to resume.")


def main(n: int, model: str):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    corpus, queries, qrels = load_scifact("test")
    retriever = DenseRetriever(corpus, cache_path=EMBEDDING_CACHE)

    sample = random.Random(0).sample(sorted(queries), min(n, len(queries)))
    path = cache_path(model)
    cached = load_cache(path)
    print(f"Model: {model}   claims: {len(sample)}   retrieval: dense top-{TOP_K}   "
          f"already cached: {sum(q in cached for q in sample)}")

    consecutive_errors = 0
    try:
        for number, qid in enumerate(sample, start=1):
            if qid in cached:
                continue
            hits = retriever.search(queries[qid], TOP_K)
            retrieved = [doc for doc, _ in hits]
            passages = [(d, corpus[d]["title"], corpus[d]["text"]) for d in retrieved]
            out = answer_claim(queries[qid], passages, model)
            if out["error"]:
                consecutive_errors += 1
                print(f"{number}/{len(sample)} {qid}: ERROR {out['error'][:80]}")
                if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                    print(f"\nStopping after {MAX_CONSECUTIVE_ERRORS} failures in a row. "
                          "Run the same command later to resume.")
                    break
                continue
            consecutive_errors = 0

            scores = score_answer(out["answer"], corpus, retrieved, qrels[qid])
            row = {"query_id": qid, "claim": queries[qid],
                   "gold_in_top5": any(qrels[qid].get(d, 0) > 0 for d in retrieved),
                   "verdict": out["answer"]["verdict"], "retrieved_ids": retrieved,
                   "cited_ids": [e["doc_id"] for e in out["answer"]["evidence"]],
                   "evidence": out["answer"]["evidence"],
                   "latency_s": out["latency_s"], "tokens": out["tokens"], **scores}
            cached[qid] = row
            DATA_DIR.mkdir(exist_ok=True)
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            print(f"{number}/{len(sample)} {qid}: {row['verdict']}  "
                  f"quotes valid {scores['valid_quotes']}/{scores['evidence_items']}")
            time.sleep(PAUSE_SECONDS)
    except KeyboardInterrupt:
        print("\nInterrupted. Progress is saved; run the same command to resume.")

    details = [cached[q] for q in sample if q in cached]
    summarize(details, corpus, model, len(sample), complete=len(details) == len(sample))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    main(args.n, args.model)