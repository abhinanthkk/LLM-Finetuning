# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/rag/test_seen.jsonl, n = 221)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 19.485 | 33.867 | +17.7 [+15.4, +20.2] (sentence-level) |
| ROUGE-L F1 | 0.323 | 0.450 | +0.128 [+0.103, +0.153] |
| Relevance (embedding cosine) | 0.849 | 0.848 | -0.001 [-0.022, +0.019] |
| Answer length (words) | 59.100 | 57.086 |  |
