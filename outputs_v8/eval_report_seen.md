# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/long/test_seen.jsonl, n = 221)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 2.971 | 23.475 | +16.8 [+14.9, +18.8] (sentence-level) |
| ROUGE-L F1 | 0.159 | 0.363 | +0.205 [+0.185, +0.225] |
| Relevance (embedding cosine) | 0.808 | 0.863 | +0.054 [+0.046, +0.063] |
| Answer length (words) | 182.869 | 64.588 |  |
