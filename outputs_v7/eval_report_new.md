# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/long/test_new.jsonl, n = 136)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 1.514 | 7.395 | +4.5 [+3.7, +5.4] (sentence-level) |
| ROUGE-L F1 | 0.132 | 0.204 | +0.072 [+0.062, +0.082] |
| Relevance (embedding cosine) | 0.823 | 0.819 | -0.003 [-0.014, +0.007] |
| Answer length (words) | 230.022 | 64.551 |  |
