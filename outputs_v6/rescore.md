# Re-scored on the same footing: outputs_v6

## test_seen (221 rows, 52 distinct questions)

| metric | base | fine-tuned | change [95% CI, by question] |
|---|---|---|---|
| number recall | 0.087 | 0.344 | +0.256 [+0.091, +0.433] |
| term recall | 0.256 | 0.450 | +0.194 [+0.099, +0.291] |
| ROUGE-L (own ref.) | 0.159 | 0.343 | +0.184 [+0.152, +0.221] |
| relevance | 0.808 | 0.861 | +0.053 [+0.035, +0.070] |
| judge (1-5) | 2.213 | 2.796 | +0.584 [+0.344, +0.833] |

Consistency (answers to rewordings of one question, cosine): 0.893 over 46 questions with rewordings

## test_unseen (268 rows, 67 distinct questions)

| metric | base | fine-tuned | change [95% CI, by question] |
|---|---|---|---|
| number recall | 0.078 | 0.178 | +0.100 [-0.007, +0.224] |
| term recall | 0.311 | 0.350 | +0.038 [-0.021, +0.106] |
| ROUGE-L (own ref.) | 0.151 | 0.268 | +0.116 [+0.091, +0.141] |
| relevance | 0.827 | 0.848 | +0.020 [+0.007, +0.033] |
| judge (1-5) | 2.410 | 2.463 | +0.052 [-0.114, +0.224] |

Consistency (answers to rewordings of one question, cosine): 0.878 over 55 questions with rewordings

## test_new (136 rows, 31 distinct questions)

| metric | base | fine-tuned | change [95% CI, by question] |
|---|---|---|---|
| number recall | 0.000 | 0.046 | +0.046 [+0.000, +0.120] |
| term recall | 0.349 | 0.339 | -0.009 [-0.086, +0.073] |
| ROUGE-L (own ref.) | 0.132 | 0.220 | +0.088 [+0.071, +0.106] |
| relevance | 0.823 | 0.829 | +0.007 [-0.010, +0.022] |
| judge (1-5) | 2.147 | 2.772 | +0.625 [+0.413, +0.855] |

Consistency (answers to rewordings of one question, cosine): 0.855 over 28 questions with rewordings
