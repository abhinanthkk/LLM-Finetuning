# v9: retrieval (RAG) + refusal training, vs no-RAG v7 and the base model with the same excerpts

Test questions are the same as v7 (seen 221, unseen 268, new 139 wordings). Prompts hold the top-2 chunks from the
hybrid retriever (right chunk retrieved for 83%). "Correct" = LLM judge >= 4 of 5.

| Group | v7 fine-tuned, no excerpts | Base + excerpts | v9 fine-tuned + excerpts |
|---|---|---|---|
| All questions (n=628) | ~30% | 82% | 82% |
| Text (n=379) | ~27% | 83% | 80% |
| Diagram (n=111) | ~23% | 82% | 86% |
| Photo (n=76) | ~34% | 76% | 91% |
| Table (n=57) | ~47% | 82% | 74% |
| Right chunk retrieved (n=519) | | 91% | 92% |
| Right chunk missed (n=109) | | 43% | 31% (65% of these refused) |

Refusal ("not in the guidance"), 150 questions whose right chunk was removed: v9 refuses 103 (69%), base 12 (8%).
False refusals when the right chunk was retrieved: v9 3%, base 0%.

Reading: the gain comes from retrieval, not from fine-tuning. The base model with the same excerpts is as accurate overall.
Fine-tuning adds the refusal behaviour and a shorter house style (27 vs 62 words); it is better on photos, worse on tables.
Train 1,500 steps (15,571 s), best val loss 0.132.
