# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/rag/test_unseen.jsonl, n = 268)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 17.359 | 29.310 | +13.8 [+12.0, +15.7] (sentence-level) |
| ROUGE-L F1 | 0.312 | 0.401 | +0.089 [+0.070, +0.107] |
| Relevance (embedding cosine) | 0.862 | 0.880 | +0.019 [+0.007, +0.030] |
| Answer length (words) | 63.358 | 62.511 |  |
