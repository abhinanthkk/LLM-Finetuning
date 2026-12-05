# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/long/test_unseen.jsonl, n = 268)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 2.485 | 14.658 | +8.7 [+7.3, +10.3] (sentence-level) |
| ROUGE-L F1 | 0.151 | 0.271 | +0.119 [+0.106, +0.134] |
| Relevance (embedding cosine) | 0.827 | 0.851 | +0.024 [+0.016, +0.031] |
| Answer length (words) | 198.093 | 64.515 |  |
