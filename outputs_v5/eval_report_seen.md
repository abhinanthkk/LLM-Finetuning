# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/long/test_seen.jsonl, n = 221)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 2.856 | 24.453 | +17.3 [+15.0, +19.5] (sentence-level) |
| ROUGE-L F1 | 0.153 | 0.361 | +0.209 [+0.187, +0.230] |
| Relevance (embedding cosine) | 0.806 | 0.855 | +0.050 [+0.040, +0.059] |
| Answer length (words) | 182.869 | 62.959 |  |
