# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/long/test_new.jsonl, n = 136)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 1.514 | 6.768 | +4.1 [+3.3, +4.9] (sentence-level) |
| ROUGE-L F1 | 0.132 | 0.200 | +0.068 [+0.058, +0.078] |
| Relevance (embedding cosine) | 0.823 | 0.816 | -0.007 [-0.016, +0.003] |
| Answer length (words) | 230.022 | 61.007 |  |
