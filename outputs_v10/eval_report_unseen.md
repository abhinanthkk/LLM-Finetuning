# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/rag_rr/test_unseen.jsonl, n = 268)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 18.196 | 29.913 | +13.2 [+11.5, +15.1] (sentence-level) |
| ROUGE-L F1 | 0.323 | 0.407 | +0.083 [+0.066, +0.101] |
| Relevance (embedding cosine) | 0.870 | 0.894 | +0.025 [+0.015, +0.033] |
| Answer length (words) | 64.444 | 63.925 |  |
