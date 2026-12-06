# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/rag/test_new.jsonl, n = 139)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 16.771 | 26.364 | +11.7 [+9.6, +14.0] (sentence-level) |
| ROUGE-L F1 | 0.285 | 0.384 | +0.099 [+0.079, +0.120] |
| Relevance (embedding cosine) | 0.857 | 0.878 | +0.021 [+0.002, +0.038] |
| Answer length (words) | 64.036 | 59.144 |  |
