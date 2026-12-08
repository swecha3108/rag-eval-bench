"""Build one comparison table from results/*.json.
Usage: python -m rag_eval.report"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
ORDER = ["bm25", "dense", "hybrid", "bm25_rerank", "hybrid_rerank"]
METRICS = ["Recall@1", "Recall@5", "Recall@10", "Recall@100", "MRR@10", "nDCG@10"]
# (method, baseline it builds on)
PAIRS = [("dense", "bm25"), ("hybrid", "bm25"), ("hybrid", "dense"),
         ("bm25_rerank", "bm25"), ("hybrid_rerank", "hybrid")]


def bootstrap_diff(baseline: list, other: list, resamples: int = 2000, seed: int = 0):
    """Paired bootstrap of the mean per-query difference (other minus baseline).
    Returns (mean difference, 2.5th percentile, 97.5th percentile)."""
    diff = np.asarray(other, dtype=float) - np.asarray(baseline, dtype=float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(diff), size=(resamples, len(diff)))
    means = diff[picks].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    runs = {}
    for path in RESULTS_DIR.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        runs[data["method"]] = data
    if "bm25" not in runs:
        raise SystemExit("Run the bm25 method first.")
    methods = [m for m in ORDER if m in runs] + sorted(m for m in runs if m not in ORDER)

    lines = ["| method | " + " | ".join(METRICS) + " | avg query (ms) |",
             "|---|" + "---|" * (len(METRICS) + 1)]
    for method in methods:
        m = runs[method]["metrics"]
        lines.append(f"| {method} | " + " | ".join(f"{m[name]:.3f}" for name in METRICS)
                     + f" | {runs[method]['avg_query_ms']:.1f} |")

    lines += ["", "nDCG@10 paired comparisons (method vs the baseline it builds on), "
                  "95% bootstrap interval over queries. An interval that includes 0 "
                  "means the gap may be noise:", ""]
    for method, baseline in PAIRS:
        if method not in runs or baseline not in runs:
            continue
        base = runs[baseline]["per_query_ndcg10"]
        other = runs[method]["per_query_ndcg10"]
        shared = sorted(set(base) & set(other))
        mean, low, high = bootstrap_diff([base[q] for q in shared], [other[q] for q in shared])
        slowdown = runs[method]["avg_query_ms"] / runs[baseline]["avg_query_ms"]
        lines.append(f"- {method} vs {baseline}: {mean:+.3f}  [{low:+.3f}, {high:+.3f}]  "
                     f"over {len(shared)} queries, latency x{slowdown:.1f}")

    report = "\n".join(lines)
    print(report)
    (RESULTS_DIR / "SUMMARY.md").write_text(report + "\n", encoding="utf-8")
    print("\nSaved results/SUMMARY.md")


if __name__ == "__main__":
    main()