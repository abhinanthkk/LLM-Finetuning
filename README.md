# OGMP Methane QA

A local question-answering assistant for oil-and-gas methane guidance. The project fine-tunes **Qwen2.5-1.5B-Instruct** with **QLoRA** on checked OGMP question-and-answer examples. The shipped adapter is **v7**.

## Quick start

### Requirements

- Python 3.14
- NVIDIA GPU with CUDA and at least 4 GB of VRAM (tested on an RTX 2050)
- The Qwen base model and sentence-embedding model are downloaded from Hugging Face when first needed

### Install and run

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Download [`v7-adapter.zip`](https://github.com/abhinanthkk/LLM-Finetuning/releases/tag/v7-adapter) and extract it into the repository:

```bash
unzip v7-adapter.zip -d outputs_v7
.venv/bin/python scripts/app.py
```

Open **http://127.0.0.1:7860**. The app shows an answer from the base model and an answer with the OGMP adapter, side by side. When a question matches a checked question in the dataset, it also displays reference-based metrics. The scorecard is a diagnostic aid; it does not certify that an answer is correct.

## System flow

```text
OGMP guidance PDFs
        ↓
Extract and prepare text, tables, figures, and descriptions
        ↓
Build evidence-checked QA pairs → paraphrases → long answers → fact-safe splits
        ↓
QLoRA fine-tuning → v7 adapter
        ↓
Local Gradio app and held-out evaluation
```

## Evaluation results

The v7 adapter was evaluated on **628 question rows** with an LLM judge. “Judged correct” means a score of **4 or 5 out of 5**.

| Test split | Rows | Base questions | Judged correct | Mean judge score |
|---|---:|---:|---:|---:|
| Seen facts | 221 | 52 | 68/221 (**31%**) | 2.87/5 |
| Unseen facts | 268 | 67 | 79/268 (**29%**) | 2.87/5 |
| New questions | 139 | 31 | 35/139 (**25%**) | 2.82/5 |
| **Total** | **628** | **150** | **182/628 (29%)** | — |

Reference-based scores for the adapted model:

| Test split | BLEU (0–100) | ROUGE-L F1 (0–1) | Semantic relevance (0–1) |
|---|---:|---:|---:|
| Seen | 21.682 | 0.350 | 0.865 |
| Unseen | 14.824 | 0.279 | 0.854 |
| New | 7.524 | 0.207 | 0.821 |

BLEU and ROUGE-L measure text overlap; semantic relevance measures similarity to the reference. These are not direct correctness scores. The judge and test set are limited, and alternate phrasings can share the same underlying fact. Treat the results as an estimate. Verify technical claims and especially numbers against the official guidance.

## Data

The prepared corpus contains **269 text chunks**, **1,304 canonical QA pairs**, and **4,490 alternate question wordings**. The active v7 training data is in `data/qa/long/`:

| File | Rows | Use |
|---|---:|---|
| `train.jsonl` | 4,011 | Adapter training examples |
| `val.jsonl` | 1,155 | Checkpoint selection and early stopping |
| `test_seen.jsonl` | 221 | Different phrasings of facts present in training |
| `test_unseen.jsonl` | 268 | Facts held out from training |
| `test_new.jsonl` | 139 | Later-added questions held out from training |
| `test.jsonl` | 489 | Combined seen and unseen test rows |

`data/qa/qa_raw.jsonl` stores canonical questions, answers, and source evidence. `paraphrases.jsonl` stores alternate wordings; `long_answers.json` stores expanded reference answers. The root-level `data/qa/*.jsonl` files contain the short-answer split.

## How the training example is built

1. `scripts/extract.py` reads the guidance PDFs and creates readable Markdown plus `data/chunks.jsonl`.
2. `scripts/figures.py`, `scripts/save_descriptions.py`, and `scripts/add_figures.py` create text descriptions for figures and add them to the source chunks.
3. `scripts/make_qa.py` creates table and prose QA pairs with evidence checks. `scripts/claude_batch.py` supports adding human-written pairs.
4. `scripts/paraphrase.py` creates alternate question wording. `scripts/expand_answers.py` expands answers using their source chunks.
5. `scripts/split_final.py` writes fact-aware training, validation, and test files.
6. `scripts/train.py` trains the adapter. `scripts/eval.py` and the evaluation utilities measure the results.

**Gold table correction:** `data/gold/tables.json` contains the hand-verified version of TGD2 Table 2.3. `extract.py` uses it because merged table cells can otherwise be misread.

## Training method

QLoRA keeps the Qwen base weights frozen and learns a small LoRA adapter on selected attention and MLP layers. The base weights are loaded in 4-bit NF4 format to reduce GPU memory use; computation uses bfloat16. Training applies loss to answer tokens, not the prompt, and the v7 run gives digit-containing tokens three times the usual loss weight.

The final run completed 2,455 training steps, reached a best validation loss of 0.025, and took about 2.9 hours on an RTX 2050 with a peak of about 2.98 GiB of GPU memory.

To train again with the v7 settings:

```bash
.venv/bin/python scripts/train.py --data data/qa/long --out outputs_v7 --num-weight 3
```

The adapter, training log, and loss plot are written under `outputs_v7/`. Back up the current adapter before retraining if you need to keep it. The script’s default numeric-token weight is 1; include `--num-weight 3` to reproduce the v7 weighting.

## Important files

| Path | Responsibility |
|---|---|
| `scripts/app.py` | Loads the base model and adapter; runs the local web app and scorecard |
| `scripts/train.py` | QLoRA fine-tuning and checkpoint selection |
| `scripts/eval.py` | Generates test answers and calculates evaluation metrics |
| `scripts/judge_saved.py` | Applies the 1–5 answer rubric to saved evaluation answers |
| `scripts/error_analysis.py`, `scripts/rescore.py` | Analyze and re-score evaluation outputs |
| `scripts/split_qa.py` | Shared system prompt and QA row helpers |
| `scripts/ui/` | App styles: layout, colors, and components |
| `data/chunks.jsonl` | Source text and figure-description chunks |
| `data/qa/long/` | Active v7 training, validation, and test examples |
| `outputs_v7/` | Evaluation and comparison summaries |
| `requirements.txt` | Pinned Python dependencies |

## Rebuilding the source data

Source PDFs are not included. To rerun extraction, place the 10 OGMP PDFs (TGD1–TGD9 and Appendix A) in `OGMP docs/`. Install Tesseract OCR for figure-text processing. The app can run from the prepared data and adapter without the source PDFs.

Generating QA pairs or expanded answers uses a Gemini-compatible API and requires `GEMINI_API_KEY` in a local `.env` file. Do not commit API keys. The prepared QA data is already included, so API access is not needed to run the app.

## Evaluation summaries

- `outputs_v7/comparison.md` — judged correctness and number-recall summary
- `outputs_v7/eval_report_seen.md` — seen-split metrics
- `outputs_v7/eval_report_unseen.md` — unseen-split metrics
- `outputs_v7/eval_report_new.md` — new-question metrics
- `outputs_v7/rescore.md` — re-scoring and uncertainty notes
