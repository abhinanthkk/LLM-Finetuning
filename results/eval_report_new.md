# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/long/test_new.jsonl, n = 139)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 1.489 | 7.175 | +4.5 [+3.5, +5.6] (sentence-level) |
| ROUGE-L F1 | 0.131 | 0.211 | +0.080 [+0.069, +0.093] |
| Relevance (embedding cosine) | 0.823 | 0.833 | +0.010 [+0.001, +0.019] |
| LLM judge (1-5) | 1.676 | 2.324 | +0.647 [+0.446, +0.849] |
| Answer length (words) | 234.432 | 72.518 |  |
