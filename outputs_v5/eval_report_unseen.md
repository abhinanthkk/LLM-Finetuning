# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/long/test_unseen.jsonl, n = 268)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 2.420 | 15.773 | +10.2 [+8.5, +11.9] (sentence-level) |
| ROUGE-L F1 | 0.150 | 0.278 | +0.129 [+0.112, +0.146] |
| Relevance (embedding cosine) | 0.822 | 0.852 | +0.030 [+0.021, +0.038] |
| Answer length (words) | 198.093 | 63.478 |  |
