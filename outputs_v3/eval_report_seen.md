# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/test_seen.jsonl, n = 221)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 0.719 | 24.753 | +20.0 [+16.6, +23.8] (sentence-level) |
| ROUGE-L F1 | 0.059 | 0.328 | +0.269 [+0.234, +0.305] |
| Relevance (embedding cosine) | 0.654 | 0.751 | +0.097 [+0.082, +0.112] |
| Answer length (words) | 182.869 | 14.262 |  |
