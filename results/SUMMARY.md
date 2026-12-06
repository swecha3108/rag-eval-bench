| method | Recall@1 | Recall@5 | Recall@10 | Recall@100 | MRR@10 | nDCG@10 | avg query (ms) |
|---|---|---|---|---|---|---|---|
| bm25 | 0.507 | 0.727 | 0.776 | 0.873 | 0.618 | 0.652 | 16.6 |
| dense | 0.576 | 0.759 | 0.836 | 0.942 | 0.682 | 0.713 | 19.6 |
| hybrid | 0.581 | 0.763 | 0.814 | 0.965 | 0.680 | 0.708 | 42.1 |

nDCG@10 difference from bm25, paired bootstrap over queries (95% interval; an interval that includes 0 means the gap may be noise):

- dense: +0.060  [+0.024, +0.095]  over 300 queries
- hybrid: +0.055  [+0.032, +0.079]  over 300 queries
