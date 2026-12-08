"""Show why quotes failed the verbatim check (reads the cache; no API calls).
Usage: python -m rag_eval.inspect_quotes"""
import sys
from difflib import SequenceMatcher

from rag_eval.data import load_scifact
from rag_eval.generate import DEFAULT_MODEL
from rag_eval.groundedness import normalize, quote_is_valid
from rag_eval.run_generation import cache_path, load_cache


def best_window(quote: str, text: str):
    """The stretch of text most similar to the quote (same length)."""
    n = len(quote)
    best_ratio, best_text = 0.0, ""
    for i in range(max(1, len(text) - n + 1)):
        window = text[i:i + n]
        ratio = SequenceMatcher(None, quote, window).ratio()
        if ratio > best_ratio:
            best_ratio, best_text = ratio, window
    return best_ratio, best_text


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    corpus, _, _ = load_scifact("test")
    cached = load_cache(cache_path(DEFAULT_MODEL))

    failures = 0
    for row in cached.values():
        for item in row["evidence"]:
            doc_id, quote = item["doc_id"], item["quote"]
            doc = corpus.get(doc_id)
            if doc is not None and quote_is_valid(
                    quote, f"{doc['title']} {doc['text']}"):
                continue  # passes the current check
            failures += 1
            print("=" * 60)
            print(f"claim {row['query_id']}   cited id as returned: {doc_id!r}")
            if doc is None:
                fixed = doc_id.removeprefix("doc ").strip()
                if fixed in corpus:
                    doc = corpus[fixed]
                    ok = quote_is_valid(quote, f"{doc['title']} {doc['text']}")
                    print(f"CATEGORY: id format ('doc ' prefix). Real id {fixed}. "
                          f"Quote valid once the prefix is removed: {ok}")
                    continue
                print("CATEGORY: cited id does not exist in the corpus")
                continue
            text = f"{doc['title']} {doc['text']}"
            ratio, window = best_window(normalize(quote), normalize(text))
            print(f"CATEGORY: quote text differs. Similarity to the closest "
                  f"passage: {ratio:.2f}")
            print("  quote  :", normalize(quote))
            print("  closest:", window)
    print(f"\n{failures} failing evidence items in the cache")


if __name__ == "__main__":
    main()