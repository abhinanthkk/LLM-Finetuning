# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/rag_rr/test_new.jsonl, n = 139)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 15.151 | 27.951 | +14.2 [+11.8, +16.5] (sentence-level) |
| ROUGE-L F1 | 0.276 | 0.390 | +0.114 [+0.089, +0.139] |
| Relevance (embedding cosine) | 0.857 | 0.891 | +0.034 [+0.021, +0.047] |
| Answer length (words) | 66.165 | 62.288 |  |
