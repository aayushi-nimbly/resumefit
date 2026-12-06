# Retrieval evaluation

- Question set: `eval-questions.json` (16 scored of 20; negative and whole-portfolio questions are skipped)
- Run at: 2026-12-06 15:31 UTC

| Mode | Hit@5 | Recall@5 | MRR | Median latency |
|---|---|---|---|---|
| vector | 0.94 | 0.91 | 0.91 | 9 ms |
| keyword | 1.00 | 0.97 | 1.00 | 0 ms |
| hybrid | 1.00 | 0.97 | 0.95 | 9 ms |

## Misses in hybrid search (no expected project in top 5)

None.
