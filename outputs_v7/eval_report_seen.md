# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/long/test_seen.jsonl, n = 221)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 2.971 | 21.682 | +15.9 [+14.1, +17.7] (sentence-level) |
| ROUGE-L F1 | 0.159 | 0.350 | +0.191 [+0.172, +0.211] |
| Relevance (embedding cosine) | 0.808 | 0.865 | +0.057 [+0.048, +0.065] |
| Answer length (words) | 182.869 | 64.923 |  |
