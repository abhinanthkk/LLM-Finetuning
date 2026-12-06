# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/rag_rr/test_seen.jsonl, n = 221)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 21.087 | 36.613 | +18.7 [+16.4, +21.2] (sentence-level) |
| ROUGE-L F1 | 0.341 | 0.470 | +0.129 [+0.105, +0.154] |
| Relevance (embedding cosine) | 0.865 | 0.895 | +0.030 [+0.014, +0.046] |
| Answer length (words) | 60.633 | 61.167 |  |
