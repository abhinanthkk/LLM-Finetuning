# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA (data/qa/long/test_unseen.jsonl, n = 272)

| Metric | Base | Fine-tuned | Change (95% CI) |
|---|---|---|---|
| BLEU (sacreBLEU corpus, 0-100) | 2.505 | 14.636 | +9.2 [+7.6, +10.7] (sentence-level) |
| ROUGE-L F1 | 0.153 | 0.276 | +0.122 [+0.106, +0.137] |
| Relevance (embedding cosine) | 0.829 | 0.858 | +0.029 [+0.021, +0.036] |
| LLM judge (1-5) | 1.746 | 2.199 | +0.452 [+0.287, +0.607] |
| Answer length (words) | 196.691 | 71.015 |  |
