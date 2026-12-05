# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/long/test_seen.jsonl, n = 221)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 2.971 | 22.177 | +16.2 [+14.2, +18.2] (sentence-level) |
| ROUGE-L F1 | 0.159 | 0.343 | +0.184 [+0.166, +0.202] |
| Relevance (embedding cosine) | 0.808 | 0.861 | +0.053 [+0.044, +0.062] |
| Answer length (words) | 182.869 | 64.905 |  |
