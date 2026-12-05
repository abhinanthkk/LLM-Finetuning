# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/rag/test_nogold.jsonl, n = 150)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 2.024 | 29.070 | +59.8 [+52.2, +67.9] (sentence-level) |
| ROUGE-L F1 | 0.182 | 0.711 | +0.529 [+0.457, +0.608] |
| Relevance (embedding cosine) | 0.469 | 0.817 | +0.348 [+0.301, +0.397] |
| Answer length (words) | 62.140 | 26.833 |  |
