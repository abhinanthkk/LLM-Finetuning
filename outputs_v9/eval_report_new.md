# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/rag/test_new.jsonl, n = 139)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 16.771 | 23.281 | +9.1 [+7.0, +11.4] (sentence-level) |
| ROUGE-L F1 | 0.285 | 0.356 | +0.071 [+0.049, +0.095] |
| Relevance (embedding cosine) | 0.857 | 0.855 | -0.002 [-0.025, +0.021] |
| Answer length (words) | 64.036 | 54.899 |  |
