# v6 (1,273 questions) vs v5 (1,122 questions), fine-tuned answers only, same judge (gemini-3.5-flash-lite)

| Test set (distinct questions) | Metric | v5 | v6 |
|---|---|---|---|
| seen (52) | judge 1-5 / judged >=4 | 2.69 / 60 | 2.80 / 50 |
| seen | ROUGE-L / number recall | 0.361 / 0.338 | 0.343 / 0.344 |
| unseen (67) | judge / judged >=4 | 2.50 / 50 | 2.46 / 41 |
| unseen | ROUGE-L / number recall | 0.278 / 0.276 | 0.268 / 0.178 |
| new (31, written after v5) | judge / judged >=4 | 2.38 / 16 | 2.77 / 24 |
| new | ROUGE-L / term recall / number recall | 0.200 / 0.262 / 0.092 | 0.220 / 0.339 / 0.046 |

Reading: on the old test sets v6 is the same as v5 within noise (the judge also rescored the base model differently
between runs: seen base 1.98 vs 2.21, so judge differences below ~0.2 mean nothing). On the 31 new questions v6 scores
higher (judge +0.39, term recall +0.08), which fits the extra questions covering neighbouring facts; but 31 questions
is few, and number recall did not improve. Verdict: the extra 151 questions help a little on new topics near them and do
not change the old results; they do not fix wrong numbers.
