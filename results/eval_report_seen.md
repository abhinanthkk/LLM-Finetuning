# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/long/test_seen.jsonl, n = 220)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 2.852 | 23.325 | +17.2 [+15.3, +19.2] (sentence-level) |
| ROUGE-L F1 | 0.157 | 0.356 | +0.199 [+0.179, +0.220] |
| Relevance (embedding cosine) | 0.808 | 0.868 | +0.060 [+0.051, +0.069] |
| LLM judge (1-5) | 1.827 | 2.705 | +0.877 [+0.686, +1.082] |
| Answer length (words) | 183.373 | 70.891 |  |
