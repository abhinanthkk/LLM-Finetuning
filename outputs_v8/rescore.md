# Re-scored on the same footing: outputs_v8

## test_seen (221 rows, 52 distinct questions)

| metric | base | fine-tuned | change [95% CI, by question] |
|---|---|---|---|
| number recall | 0.087 | 0.310 | +0.223 [+0.058, +0.402] |
| term recall | 0.256 | 0.441 | +0.185 [+0.082, +0.282] |
| ROUGE-L (own ref.) | 0.159 | 0.363 | +0.205 [+0.168, +0.244] |
| relevance | 0.808 | 0.863 | +0.054 [+0.040, +0.069] |
| judge (1-5) | 2.118 | 2.814 | +0.697 [+0.454, +0.931] |

Consistency (answers to rewordings of one question, cosine): 0.885 over 46 questions with rewordings

## test_unseen (268 rows, 67 distinct questions)

| metric | base | fine-tuned | change [95% CI, by question] |
|---|---|---|---|
| number recall | 0.078 | 0.259 | +0.182 [+0.030, +0.369] |
| term recall | 0.311 | 0.384 | +0.073 [-0.000, +0.151] |
| ROUGE-L (own ref.) | 0.151 | 0.271 | +0.119 [+0.094, +0.149] |
| relevance | 0.827 | 0.851 | +0.024 [+0.011, +0.037] |
| judge (1-5) | 2.601 | 2.910 | +0.310 [+0.104, +0.537] |

Consistency (answers to rewordings of one question, cosine): 0.877 over 55 questions with rewordings

## test_new (139 rows, 31 distinct questions)

| metric | base | fine-tuned | change [95% CI, by question] |
|---|---|---|---|
| number recall | 0.000 | 0.000 | +0.000 [+0.000, +0.000] |
| term recall | 0.338 | 0.262 | -0.076 [-0.149, -0.001] |
| ROUGE-L (own ref.) | 0.131 | 0.209 | +0.079 [+0.063, +0.096] |
| relevance | 0.823 | 0.812 | -0.011 [-0.028, +0.006] |
| judge (1-5) | 2.424 | 2.719 | +0.295 [+0.038, +0.577] |

Consistency (answers to rewordings of one question, cosine): 0.849 over 29 questions with rewordings
