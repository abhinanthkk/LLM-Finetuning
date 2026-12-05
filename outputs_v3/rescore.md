# Re-scored on the same footing: outputs_v3

## test_seen (221 rows, 52 distinct questions)

| metric | base | fine-tuned | change [95% CI, by question] |
|---|---|---|---|
| number recall | 0.087 | 0.341 | +0.254 [+0.068, +0.448] |
| term recall | 0.256 | 0.291 | +0.035 [-0.058, +0.128] |
| ROUGE-L (own ref.) | 0.059 | 0.328 | +0.269 [+0.199, +0.344] |
| relevance | 0.654 | 0.751 | +0.097 [+0.069, +0.126] |
| judge (1-5) | 2.253 | 2.566 | +0.312 [-0.045, +0.661] |

Consistency (answers to rewordings of one question, cosine): 0.828 over 46 questions with rewordings

## test_unseen (268 rows, 67 distinct questions)

| metric | base | fine-tuned | change [95% CI, by question] |
|---|---|---|---|
| number recall | 0.078 | 0.211 | +0.134 [+0.004, +0.307] |
| term recall | 0.311 | 0.207 | -0.104 [-0.161, -0.043] |
| ROUGE-L (own ref.) | 0.065 | 0.237 | +0.172 [+0.128, +0.226] |
| relevance | 0.666 | 0.706 | +0.040 [+0.013, +0.072] |
| judge (1-5) | 2.201 | 2.552 | +0.351 [+0.091, +0.625] |

Consistency (answers to rewordings of one question, cosine): 0.766 over 55 questions with rewordings
