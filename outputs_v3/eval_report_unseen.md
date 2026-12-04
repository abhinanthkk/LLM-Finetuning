# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/test_unseen.jsonl, n = 268)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 0.502 | 12.667 | +10.9 [+8.3, +13.6] (sentence-level) |
| ROUGE-L F1 | 0.065 | 0.237 | +0.172 [+0.146, +0.199] |
| Relevance (embedding cosine) | 0.666 | 0.706 | +0.040 [+0.024, +0.055] |
| Answer length (words) | 198.093 | 18.705 |  |
