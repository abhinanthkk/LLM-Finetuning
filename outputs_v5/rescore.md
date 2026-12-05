# Re-scored on the same footing: outputs_v5

## test_seen (221 rows, 52 distinct questions)

| metric | base | fine-tuned | change [95% CI, by question] |
|---|---|---|---|
| number recall | 0.087 | 0.338 | +0.251 [+0.114, +0.401] |
| term recall | 0.256 | 0.412 | +0.156 [+0.076, +0.242] |
| ROUGE-L (own ref.) | 0.153 | 0.361 | +0.209 [+0.172, +0.249] |
| relevance | 0.806 | 0.855 | +0.050 [+0.033, +0.068] |
| judge (1-5) | 1.977 | 2.688 | +0.710 [+0.425, +1.009] |

Consistency (answers to rewordings of one question, cosine): 0.887 over 46 questions with rewordings

## test_unseen (268 rows, 67 distinct questions)

| metric | base | fine-tuned | change [95% CI, by question] |
|---|---|---|---|
| number recall | 0.078 | 0.276 | +0.199 [+0.048, +0.390] |
| term recall | 0.311 | 0.360 | +0.049 [-0.019, +0.126] |
| ROUGE-L (own ref.) | 0.150 | 0.278 | +0.129 [+0.099, +0.160] |
| relevance | 0.822 | 0.852 | +0.030 [+0.015, +0.045] |
| judge (1-5) | 2.146 | 2.500 | +0.354 [+0.173, +0.541] |

Consistency (answers to rewordings of one question, cosine): 0.870 over 55 questions with rewordings

## test_new (136 rows, 31 distinct questions)

| metric | base | fine-tuned | change [95% CI, by question] |
|---|---|---|---|
| number recall | 0.000 | 0.092 | +0.092 [+0.000, +0.240] |
| term recall | 0.349 | 0.262 | -0.087 [-0.152, -0.026] |
| ROUGE-L (own ref.) | 0.132 | 0.200 | +0.068 [+0.053, +0.083] |
| relevance | 0.823 | 0.816 | -0.007 [-0.021, +0.007] |
| judge (1-5) | 2.088 | 2.382 | +0.294 [+0.055, +0.528] |

Consistency (answers to rewordings of one question, cosine): 0.831 over 28 questions with rewordings
