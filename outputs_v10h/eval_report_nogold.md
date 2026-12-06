# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/rag/test_nogold.jsonl, n = 150)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 2.024 | 15.305 | +41.3 [+33.3, +49.6] (sentence-level) |
| ROUGE-L F1 | 0.182 | 0.538 | +0.356 [+0.282, +0.434] |
| Relevance (embedding cosine) | 0.469 | 0.709 | +0.240 [+0.192, +0.288] |
| Answer length (words) | 62.140 | 37.187 |  |
