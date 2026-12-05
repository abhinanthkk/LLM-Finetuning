# v8 (v7 settings + 31 new diagram/photo pairs) vs v7, fine-tuned answers, judge gemini-3.5-flash-lite

| Test set | Metric | v7 | v8 |
|---|---|---|---|
| seen (52 q) | judge / judged >=4 / number recall | 2.87 / 68 / 0.318 | 2.81 / 63 / 0.310 |
| unseen (67 q) | judge / judged >=4 / number recall | 2.87 / 79 / 0.287 | 2.91 / 94 / 0.259 |
| new (31 q, 139 rows) | judge / judged >=4 / number recall | 2.81 / 35 / 0.127 | 2.72 / 23 / 0.000 |

Judged correct (4-5) by kind, all three sets (rows): diagram (111) 23% -> 34%; photo (76) 34% -> 20%; text (379) 26% -> 26%;
table (57) 47% -> 47%; equation (5) too few.

The judge scored the unchanged base model differently between the two runs (unseen 2.40 vs 2.60), so differences of
this size are partly judge noise. Diagrams improved but photos fell, and overall v8 is the same as v7. v7 stays final.
