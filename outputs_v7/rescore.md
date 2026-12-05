# Re-scored on the same footing: outputs_v7

## test_seen (221 rows, 52 distinct questions)

| metric | base | fine-tuned | change [95% CI, by question] |
|---|---|---|---|
| number recall | 0.087 | 0.318 | +0.231 [+0.057, +0.420] |
| term recall | 0.256 | 0.460 | +0.204 [+0.115, +0.297] |
| ROUGE-L (own ref.) | 0.159 | 0.350 | +0.191 [+0.156, +0.228] |
| relevance | 0.808 | 0.865 | +0.057 [+0.041, +0.072] |
| judge (1-5) | 2.276 | 2.869 | +0.593 [+0.345, +0.830] |

Consistency (answers to rewordings of one question, cosine): 0.889 over 46 questions with rewordings

## test_unseen (268 rows, 67 distinct questions)

| metric | base | fine-tuned | change [95% CI, by question] |
|---|---|---|---|
| number recall | 0.078 | 0.287 | +0.210 [+0.061, +0.394] |
| term recall | 0.311 | 0.389 | +0.078 [+0.013, +0.151] |
| ROUGE-L (own ref.) | 0.151 | 0.279 | +0.127 [+0.102, +0.154] |
| relevance | 0.827 | 0.854 | +0.026 [+0.014, +0.038] |
| judge (1-5) | 2.399 | 2.869 | +0.470 [+0.219, +0.726] |

Consistency (answers to rewordings of one question, cosine): 0.876 over 55 questions with rewordings

## test_new (136 rows, 31 distinct questions)

| metric | base | fine-tuned | change [95% CI, by question] |
|---|---|---|---|
| number recall | 0.000 | 0.115 | +0.115 [+0.000, +0.200] |
| term recall | 0.349 | 0.291 | -0.058 [-0.133, +0.026] |
| ROUGE-L (own ref.) | 0.132 | 0.204 | +0.072 [+0.057, +0.088] |
| relevance | 0.823 | 0.819 | -0.003 [-0.021, +0.013] |
| judge (1-5) | 2.287 | 2.824 | +0.537 [+0.267, +0.839] |

Consistency (answers to rewordings of one question, cosine): 0.858 over 28 questions with rewordings
