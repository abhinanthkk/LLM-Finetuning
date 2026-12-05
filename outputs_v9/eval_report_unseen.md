# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/rag/test_unseen.jsonl, n = 268)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 17.359 | 28.051 | +12.9 [+11.0, +14.9] (sentence-level) |
| ROUGE-L F1 | 0.312 | 0.388 | +0.077 [+0.057, +0.096] |
| Relevance (embedding cosine) | 0.862 | 0.840 | -0.021 [-0.040, -0.002] |
| Answer length (words) | 63.358 | 56.735 |  |
