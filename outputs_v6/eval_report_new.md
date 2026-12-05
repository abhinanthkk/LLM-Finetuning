# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/long/test_new.jsonl, n = 136)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 1.514 | 8.260 | +5.2 [+4.2, +6.3] (sentence-level) |
| ROUGE-L F1 | 0.132 | 0.220 | +0.088 [+0.077, +0.099] |
| Relevance (embedding cosine) | 0.823 | 0.829 | +0.007 [-0.004, +0.018] |
| Answer length (words) | 230.022 | 63.375 |  |
