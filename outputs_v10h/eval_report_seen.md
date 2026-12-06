# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/rag/test_seen.jsonl, n = 221)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 19.485 | 34.525 | +17.8 [+15.5, +20.2] (sentence-level) |
| ROUGE-L F1 | 0.323 | 0.445 | +0.122 [+0.098, +0.147] |
| Relevance (embedding cosine) | 0.849 | 0.865 | +0.016 [-0.001, +0.034] |
| Answer length (words) | 59.100 | 60.186 |  |
