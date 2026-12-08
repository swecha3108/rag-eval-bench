"""Run claim verification with retrieved context and score its groundedness.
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
from rag_eval.groundedness import score_answer
from rag_eval.run_eval import EMBEDDING_CACHE

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
TOP_K = 5
PAUSE_SECONDS = 2


def pct(part: int, whole: int) -> str:
    return f"{part}/{whole} ({100 * part / whole:.0f}%)" if whole else "n/a"


def main(n: int, model: str):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    corpus, queries, qrels = load_scifact("test")
    retriever = DenseRetriever(corpus, cache_path=EMBEDDING_CACHE)

    sample = random.Random(0).sample(sorted(queries), min(n, len(queries)))
    print(f"Model: {model}   claims: {len(sample)}   retrieval: dense top-{TOP_K}")

    records, details, errors = [], [], []
    for number, qid in enumerate(sample, start=1):
        hits = retriever.search(queries[qid], TOP_K)
        retrieved = [doc for doc, _ in hits]
        passages = [(d, corpus[d]["title"], corpus[d]["text"]) for d in retrieved]
        out = answer_claim(queries[qid], passages, model)
        if out["error"]:
            errors.append(qid)
            print(f"{number}/{len(sample)} {qid}: ERROR {out['error'][:80]}")
            continue

        scores = score_answer(out["answer"], corpus, retrieved, qrels[qid])
        gold_in_top = any(qrels[qid].get(d, 0) > 0 for d in retrieved)
        record = {"query_id": qid, "gold_in_top5": gold_in_top,
                  "verdict": out["answer"]["verdict"], "retrieved_ids": retrieved,
                  "cited_ids": [e["doc_id"] for e in out["answer"]["evidence"]],
                  "latency_s": out["latency_s"], "tokens": out["tokens"], **scores}
        records.append(record)
        details.append({**record, "claim": queries[qid], "evidence": out["answer"]["evidence"]})
        print(f"{number}/{len(sample)} {qid}: {record['verdict']}  "
              f"quotes valid {scores['valid_quotes']}/{scores['evidence_items']}")
        time.sleep(PAUSE_SECONDS)

    # ----- summary -----
    n_ok = len(records)
    print("\n" + "=" * 50)
    print(f"Model: {model}   scored claims: {n_ok}   errors: {len(errors)}")
    if not n_ok:
        return
    verdicts = {}
    for r in records:
        verdicts[r["verdict"]] = verdicts.get(r["verdict"], 0) + 1
    print("Verdicts:", verdicts)

    items = sum(r["evidence_items"] for r in records)
    print(f"\nEvidence quotes: {items}")
    print("  verbatim in the cited document:", pct(sum(r["valid_quotes"] for r in records), items))
    print("  cited document was among the retrieved top 5:",
          pct(sum(r["cited_retrieved"] for r in records), items))
    print("  cited document is gold-relevant:", pct(sum(r["cited_gold"] for r in records), items))
    print("Answers where every quote is valid:", pct(sum(r["all_quotes_valid"] for r in records), n_ok))
    print("SUPPORTED/CONTRADICTED without any evidence:",
          pct(sum(r["verdict_without_evidence"] for r in records), n_ok))

    print("\nAbstention (NOT_ENOUGH_INFO rate):")
    for label, flag in (("gold evidence IS in the retrieved top 5", True),
                        ("gold evidence is NOT in the retrieved top 5", False)):
        group = [r for r in records if r["gold_in_top5"] == flag]
        nei = sum(r["verdict"] == "NOT_ENOUGH_INFO" for r in group)
        print(f"  {label}: {pct(nei, len(group))}")

    latencies = [r["latency_s"] for r in records if r["latency_s"]]
    tokens = [r["tokens"] for r in records if r["tokens"]]
    if latencies:
        print(f"\nAverage latency: {sum(latencies) / len(latencies):.1f}s")
    if tokens:
        print(f"Average tokens per claim: {sum(tokens) / len(tokens):.0f}")

    bad = [d for d in details for e in d["evidence"]
           if e["doc_id"] in corpus and not d["all_quotes_valid"]][:0]
    print("\nExamples of quotes that were NOT verbatim:")
    shown = 0
    from rag_eval.groundedness import quote_is_valid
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

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "generation.json").write_text(json.dumps(
        {"model": model, "retrieval": f"dense top-{TOP_K}", "claims": n_ok,
         "errors": errors, "records": records}, indent=2), encoding="utf-8")
    (DATA_DIR / "generation_details.json").write_text(
        json.dumps(details, indent=2), encoding="utf-8")
    print("\nSaved results/generation.json (no dataset text) and "
          "data/generation_details.json (full text, not committed)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    main(args.n, args.model)