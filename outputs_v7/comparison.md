# v7 (number tokens weighted x3 in the loss) vs v6 vs v5, fine-tuned answers, judge gemini-3.5-flash-lite

| Test set | Metric | v5 | v6 | v7 |
|---|---|---|---|---|
| seen (52 q) | judge / judged >=4 | 2.69 / 60 | 2.80 / 50 | 2.87 / 68 |
| seen | number recall | 0.338 | 0.344 | 0.318 |
| unseen (67 q) | judge / judged >=4 | 2.50 / 50 | 2.46 / 41 | 2.87 / 79 |
| unseen | number recall | 0.276 | 0.178 | 0.287 |
| new (31 q) | judge / judged >=4 | 2.38 / 16 | 2.77 / 24 | 2.82 / 35 |
| new | number recall | 0.092 | 0.046 | 0.115 |

The judge scored the unchanged base model about the same in the v6 and v7 runs on unseen facts (2.41 and 2.40), so the
unseen gain of 0.4 is not judge drift. Seen-fact number recall did not move (0.32 to 0.34), and per-question
confidence intervals (rescore.md) are wide with 31 to 67 questions per set. Verdict: weighting number tokens helped,
most clearly on unseen and new facts; numbers are still often wrong (number recall about 0.3 on seen, 0.1 on new).
