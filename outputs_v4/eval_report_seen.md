# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/test_seen.jsonl, n = 221)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 0.719 | 20.316 | +15.3 [+12.4, +18.6] (sentence-level) |
| ROUGE-L F1 | 0.059 | 0.290 | +0.231 [+0.201, +0.263] |
| Relevance (embedding cosine) | 0.654 | 0.741 | +0.087 [+0.071, +0.102] |
| Answer length (words) | 182.869 | 17.072 |  |
