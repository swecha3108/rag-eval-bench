# rag-eval-bench
Evaluating retrieval methods for RAG on BEIR SciFact: BM25, embeddings, hybrid search and reranking
# rag-eval-bench

![CI](https://github.com/swecha3108/rag-eval-bench/actions/workflows/ci.yml/badge.svg)

Evaluating retrieval methods for RAG on BEIR SciFact (scientific claim retrieval): BM25, embedding search, hybrid fusion and cross-encoder reranking, compared with paired bootstrap confidence intervals. A second experiment sends the retrieved abstracts to Gemini for claim verification and checks, without an LLM judge, whether its cited quotes are real.

## Pipeline

```mermaid
flowchart TD
  C["Scientific claim"] --> B["BM25 keyword search"]
  C --> D["Dense search: bge-small-en-v1.5"]
  B --> H["Hybrid: reciprocal rank fusion"]
  D --> H
  H --> R["Optional: cross-encoder rerank of the top 30"]
  D --> T["Top 5 abstracts (dense retrieval)"]
  T --> G["Gemini: verdict plus quoted evidence"]
  G --> Q["Groundedness checks: verbatim quotes, citations, abstention"]
```

## Retrieval results

Data: BEIR SciFact test split, 5,183 abstracts and 300 claims with relevance labels. Embeddings use `BAAI/bge-small-en-v1.5`. The reranker is `cross-encoder/ms-marco-MiniLM-L6-v2` on the top 30 candidates. Latency is the average per query on a CPU laptop.

| method | Recall@1 | Recall@5 | Recall@10 | Recall@100 | MRR@10 | nDCG@10 | avg query |
|---|---|---|---|---|---|---|---|
| BM25 | 0.507 | 0.727 | 0.776 | 0.873 | 0.618 | 0.652 | 17 ms |
| dense | 0.576 | 0.759 | 0.836 | 0.942 | 0.682 | 0.713 | 20 ms |
| hybrid (RRF) | 0.581 | 0.763 | 0.814 | 0.965 | 0.680 | 0.708 | 42 ms |
| BM25 + rerank | 0.548 | 0.733 | 0.799 | 0.873 | 0.652 | 0.680 | 2,087 ms |
| hybrid + rerank | 0.554 | 0.751 | 0.834 | 0.965 | 0.664 | 0.697 | 2,170 ms |

Paired comparisons on nDCG@10, each method against the one it builds on. The intervals are 95% bootstrap intervals over the 300 queries.

| comparison | difference | 95% interval | latency |
|---|---|---|---|
| dense vs BM25 | +0.060 | [+0.024, +0.095] | x1.2 |
| hybrid vs BM25 | +0.055 | [+0.032, +0.079] | x2.5 |
| hybrid vs dense | -0.005 | [-0.034, +0.022] | x2.1 |
| BM25 + rerank vs BM25 | +0.028 | [+0.001, +0.056] | x125.6 |
| hybrid + rerank vs hybrid | -0.011 | [-0.040, +0.020] | x51.6 |

What this shows:

- Embedding search beat BM25 by about 0.06 nDCG@10, and the interval excludes zero.
- Hybrid search and dense search are not distinguishable on nDCG@10. Hybrid has the highest Recall@100 (0.965 against 0.942); that gap was not tested.
- The reranker raised BM25's nDCG@10 slightly, with an interval whose lower edge is +0.001, at about 126 times the latency. On top of hybrid it made no measurable difference, at about 52 times the latency. Recall@100 is unchanged because only the top 30 are reordered.

## Claim verification with Gemini

A random sample of 60 test claims (fixed seed) was answered with `gemini-3.5-flash-lite`, given the dense top-5 abstracts. The model returns a verdict (SUPPORTED, CONTRADICTED or NOT_ENOUGH_INFO) and quoted evidence. One run, temperature 0.

| check | result |
|---|---|
| verdicts | 17 supported, 12 contradicted, 31 not enough info |
| quotes found word for word in the cited abstract | 35/39 (90%) |
| answers where every quote is valid | 56/60 (93%) |
| cited abstract was among the retrieved top 5 | 38/39 (97%) |
| cited abstract is labeled relevant in the benchmark | 29/39 (74%) |
| SUPPORTED or CONTRADICTED with no evidence | 0/60 |
| declined when a labeled relevant abstract was in the top 5 | 14/40 (35%) |
| declined when no labeled relevant abstract was in the top 5 | 17/20 (85%) |

The model declined far more often when the evidence had not been retrieved, which suggests it mostly relies on the supplied context. The two groups hold only 40 and 20 claims, so this is indicative, with no significance test.

All four failed quotes were formatting differences: a trailing period, an added ellipsis, missing spaces in the source text, and one id returned with a `doc ` prefix copied from the prompt label (the only citation outside the retrieved top 5). None changed the quoted content. This was established by reading the four items, and the scorer was not changed.

## Limitations

- One dataset of short scientific abstracts, evaluated on its test split only. No chunking experiments, since the documents are not long.
- Models, the reranker depth (30) and the fusion constant (60) were fixed in advance and not tuned. Dense retrieval was chosen for the generation experiment after seeing the retrieval results.
- Five paired comparisons were run at 95% each with no adjustment for multiple comparisons.
- The reranker was trained on web-search data and SciFact queries are scientific claims. A domain mismatch is a possible explanation for its weak result, but it was not tested.
- Verdict correctness was not scored, only groundedness. A SUPPORTED answer with a real quote can still be wrong.
- Generation results come from 60 claims and one run. Benchmark labels are incomplete, so "cited abstract is labeled relevant" is a lower bound on relevance.
- The prompt labels passages with `[doc <id>]`, which led the model to return a prefixed id once. A fix would be to use opaque labels.
- Free-tier Gemini capacity returned frequent 503 errors. The generation runner caches each claim so an interrupted run can resume.
- Index build time is not reported for dense and hybrid, because embeddings are cached after the first run.
- The dataset is not redistributed in this repo. Check its license and cite the sources below.

## Reproduce

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q                       # 27 offline tests
python -m rag_eval.data                   # downloads SciFact, or place scifact.zip in data\ yourself
python -m rag_eval.run_eval --method bm25
python -m rag_eval.run_eval --method dense
python -m rag_eval.run_eval --method hybrid
python -m rag_eval.run_eval --method bm25_rerank
python -m rag_eval.run_eval --method hybrid_rerank
python -m rag_eval.report                 # table plus bootstrap intervals
```

For the Gemini experiment, copy `.env.example` to `.env`, add your API key, then run `python -m rag_eval.run_generation --n 60`. `results/generation.json` holds only ids, verdicts and counts, with no dataset text.

## Structure

```
rag_eval/   data loader, metrics, retrievers, report, generation and groundedness checks
tests/      offline unit tests (metrics checked against hand-computed values)
results/    metrics per method, the comparison summary, generation results
```

## Next steps

- Use opaque passage labels in the generation prompt and rerun.
- Score verdict correctness, which would need support and contradict labels.
- Try a reranker trained on scientific text.
- Repeat the generation run to measure variation between runs.

## Data and sources

- BEIR: Thakur et al., "BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models" (NeurIPS 2021, Datasets and Benchmarks).
- SciFact: Wadden et al., "Fact or Fiction: Verifying Scientific Claims" (EMNLP 2020).