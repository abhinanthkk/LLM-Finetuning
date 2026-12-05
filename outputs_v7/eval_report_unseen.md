# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/long/test_unseen.jsonl, n = 268)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 2.485 | 14.824 | +9.2 [+7.8, +10.7] (sentence-level) |
| ROUGE-L F1 | 0.151 | 0.279 | +0.127 [+0.113, +0.142] |
| Relevance (embedding cosine) | 0.827 | 0.854 | +0.026 [+0.019, +0.033] |
| Answer length (words) | 198.093 | 64.015 |  |
