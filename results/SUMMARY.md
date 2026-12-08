| method | Recall@1 | Recall@5 | Recall@10 | Recall@100 | MRR@10 | nDCG@10 | avg query (ms) |
|---|---|---|---|---|---|---|---|
| bm25 | 0.507 | 0.727 | 0.776 | 0.873 | 0.618 | 0.652 | 16.6 |
| dense | 0.576 | 0.759 | 0.836 | 0.942 | 0.682 | 0.713 | 19.6 |
| hybrid | 0.581 | 0.763 | 0.814 | 0.965 | 0.680 | 0.708 | 42.1 |
| hybrid_rerank | 0.554 | 0.751 | 0.834 | 0.965 | 0.664 | 0.697 | 2169.9 |
| bm25_rerank | 0.548 | 0.733 | 0.799 | 0.873 | 0.652 | 0.680 | 2086.8 |

nDCG@10 difference from bm25, paired bootstrap over queries (95% interval; an interval that includes 0 means the gap may be noise):

- dense: +0.060  [+0.024, +0.095]  over 300 queries
- hybrid: +0.055  [+0.032, +0.079]  over 300 queries
- hybrid_rerank: +0.045  [+0.014, +0.076]  over 300 queries
- bm25_rerank: +0.028  [+0.001, +0.056]  over 300 queries
