# Accuracy experiments: v7, v11, v12a, v12b

All numbers use one judge and one set of frozen test questions (220 seen, 272 unseen, 139 new). The judge is
`nvidia/nemotron-3-ultra-550b-a55b` with thinking off, scoring each answer 1-5 against the reference answer. It is
stricter than the Gemini judge behind earlier README numbers (v7 scores 31% / 29% / 25% there, 23.7% / 15.2% / 12.9% here),
so compare rows of this table only with each other.

| run | what changed | judged correct (>=4) | judged poor (<=2) | mean judge (1-5) |
|---|---|---:|---:|---:|
| v7 (published earlier) | the original data | 17.7% | 75.2% | 2.09 |
| v11 | all 31 tables rebuilt from checked cells | 17.1% | 76.4% | 2.13 |
| **v12a** | + 1,882 extra distinct questions about the same facts | **19.0%** | **67.5%** | **2.31** |
| v12b | v12a data with short answers | 20.1%* | 73.9%* | 2.20* |

*v12b is judged against the short reference. On that same short reference v12a scores 24.4% correct and mean 2.41,
so long answers beat short ones and the final model uses long answers.

By split (judged correct): seen 23.7 / 27.3 / 25.9, unseen 15.2 / 10.3 / 13.2, new 12.9 / 14.4 / 19.4 for v7 / v11 / v12a.

Paired by question, v12a minus v11 is +0.18 mean judge score (95% interval +0.04 to +0.33), and v12a minus v7 is +0.23
(+0.09 to +0.37).

## Random sample of 100 test questions (35 seen, 45 unseen, 20 new)

| model | mean judge | judged correct | judged poor | ROUGE-L |
|---|---:|---:|---:|---:|
| base Qwen2.5-1.5B, no fine-tuning | 1.73 | 4% | 91% | 0.154 |
| v7 | 2.15 | 18% | 76% | 0.306 |
| v11 | 2.13 | 18% | 74% | 0.322 |
| v12a | 2.37 | 19% | 62% | 0.317 |

## Other findings

- v11 answers 98.8% of questions from its own training set correctly (ROUGE-L 0.99): it memorises the training questions.
  The limit is carrying a fact to a differently worded question, not fitting the training data.
- A repetition penalty of 1.1 at decoding changes nothing (mean 2.52 both ways on the seen split).
- The test sets are small (52, 67 and 31 distinct questions), so differences of a few points between runs are noise.
- The final model `outputs_final` was trained on every fact, held-out ones included, so it has no honest test score.
  Expect roughly the v12a numbers on new questions. The adapter is published as the `v12-adapter` release; v7 stays available as `v7-adapter`.
- v12c (rank 32, up to 8 epochs) was skipped. The fp16 option in `train.py` and `eval.py` is untested on a real T4.
