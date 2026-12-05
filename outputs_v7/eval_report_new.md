# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/long/test_new.jsonl, n = 139)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 1.489 | 7.524 | +4.6 [+3.8, +5.6] (sentence-level) |
| ROUGE-L F1 | 0.131 | 0.207 | +0.077 [+0.067, +0.087] |
| Relevance (embedding cosine) | 0.823 | 0.821 | -0.002 [-0.012, +0.009] |
| Answer length (words) | 234.432 | 64.899 |  |
