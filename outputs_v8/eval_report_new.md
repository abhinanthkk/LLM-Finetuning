# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/long/test_new.jsonl, n = 139)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 1.489 | 7.227 | +4.4 [+3.5, +5.5] (sentence-level) |
| ROUGE-L F1 | 0.131 | 0.209 | +0.079 [+0.068, +0.090] |
| Relevance (embedding cosine) | 0.823 | 0.812 | -0.011 [-0.021, -0.001] |
| Answer length (words) | 234.432 | 63.288 |  |
