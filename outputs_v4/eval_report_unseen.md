# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/test_unseen.jsonl, n = 268)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 0.502 | 10.451 | +9.8 [+7.5, +12.3] (sentence-level) |
| ROUGE-L F1 | 0.065 | 0.229 | +0.163 [+0.140, +0.188] |
| Relevance (embedding cosine) | 0.666 | 0.706 | +0.040 [+0.025, +0.055] |
| Answer length (words) | 198.093 | 20.269 |  |
