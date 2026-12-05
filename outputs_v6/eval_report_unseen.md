# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/long/test_unseen.jsonl, n = 268)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 2.485 | 14.465 | +8.8 [+7.4, +10.2] (sentence-level) |
| ROUGE-L F1 | 0.151 | 0.268 | +0.116 [+0.103, +0.130] |
| Relevance (embedding cosine) | 0.827 | 0.848 | +0.020 [+0.013, +0.027] |
| Answer length (words) | 198.093 | 63.922 |  |
