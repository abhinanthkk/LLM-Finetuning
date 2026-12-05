# Re-scored on the same footing: outputs_v9

## test_seen (221 rows, 52 distinct questions)

| metric | base | fine-tuned | change [95% CI, by question] |
|---|---|---|---|
| number recall | 0.826 | 0.769 | -0.056 [-0.185, +0.052] |
| term recall | 0.648 | 0.701 | +0.053 [-0.019, +0.125] |
| ROUGE-L (own ref.) | 0.323 | 0.450 | +0.128 [+0.084, +0.176] |
| relevance | 0.849 | 0.848 | -0.001 [-0.038, +0.033] |
| judge (1-5) | 4.344 | 4.452 | +0.109 [-0.095, +0.304] |

Consistency (answers to rewordings of one question, cosine): 0.910 over 46 questions with rewordings

## test_unseen (268 rows, 67 distinct questions)

| metric | base | fine-tuned | change [95% CI, by question] |
|---|---|---|---|
| number recall | 0.795 | 0.891 | +0.095 [+0.024, +0.207] |
| term recall | 0.648 | 0.690 | +0.042 [-0.029, +0.109] |
| ROUGE-L (own ref.) | 0.312 | 0.388 | +0.077 [+0.043, +0.110] |
| relevance | 0.862 | 0.840 | -0.021 [-0.058, +0.014] |
| judge (1-5) | 4.560 | 4.354 | -0.205 [-0.433, -0.004] |

Consistency (answers to rewordings of one question, cosine): 0.902 over 55 questions with rewordings

## test_new (139 rows, 31 distinct questions)

| metric | base | fine-tuned | change [95% CI, by question] |
|---|---|---|---|
| number recall | 0.933 | 1.000 | +0.067 [+0.000, +0.200] |
| term recall | 0.690 | 0.708 | +0.018 [-0.078, +0.106] |
| ROUGE-L (own ref.) | 0.285 | 0.356 | +0.071 [+0.040, +0.104] |
| relevance | 0.857 | 0.855 | -0.002 [-0.033, +0.029] |
| judge (1-5) | 4.424 | 4.367 | -0.058 [-0.203, +0.087] |

Consistency (answers to rewordings of one question, cosine): 0.881 over 29 questions with rewordings
