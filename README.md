# OGMP Methane QA

A local question-answering assistant for oil-and-gas methane guidance. The project fine-tunes **Qwen2.5-1.5B-Instruct** with **QLoRA** on checked OGMP question-and-answer examples. Two adapters are published as releases: **v12** (trained on all facts, the app default) and **v7** (the one benchmarked below).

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

Download [`v12-adapter.zip`](https://github.com/abhinanthkk/LLM-Finetuning/releases/tag/v12-adapter) (the app default) or [`v7-adapter.zip`](https://github.com/abhinanthkk/LLM-Finetuning/releases/tag/v7-adapter) and extract it into the repository:

```bash
unzip v12-adapter.zip -d outputs_final     # or: unzip v7-adapter.zip -d outputs_v7
.venv/bin/python scripts/app.py
```

The app uses `outputs_final/adapter` (the all-facts model) when that folder exists and the v7 adapter otherwise. Pick one with `--adapter outputs_v7/adapter` or `--adapter outputs_final/adapter`.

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

The v7 adapter was evaluated on **628 held-out question rows**. These automatic metrics compare model answers with the project’s reference answers.

| Test split | Rows | Base questions | BLEU (0–100) | ROUGE-L F1 (0–1) | Semantic relevance (0–1) |
|---|---:|---:|---:|---:|---:|
| Seen facts | 221 | 52 | 21.682 | 0.350 | 0.865 |
| Unseen facts | 268 | 67 | 14.824 | 0.279 | 0.854 |
| New questions | 139 | 31 | 7.524 | 0.207 | 0.821 |

BLEU and ROUGE-L measure text overlap; semantic relevance measures similarity to the reference. None is a direct guarantee of factual correctness. Alternate phrasings can share an underlying fact, and the test set is limited. Verify technical claims and especially numbers against the official guidance.

## Data

The prepared corpus contains **269 text chunks**, **3,198 canonical QA pairs**, and **4,506 alternate question wordings** (the 1,882 later-added questions are distinct questions about the same facts and have none), built from the hand-checked tables. The training data is in `data/qa/long/`. The v7 adapter was trained on the earlier version of this data (1,304 pairs, 4,011 training rows) before the table corrections and the extra questions, so its benchmark above is not re-measured on these files (see `outputs_v12a/comparison.md` for a like-for-like comparison):

| File | Rows | Use |
|---|---:|---|
| `train.jsonl` | 5,535 | Adapter training examples |
| `val.jsonl` | 1,538 | Checkpoint selection and early stopping |
| `test_seen.jsonl` | 220 | Different phrasings of facts present in training |
| `test_unseen.jsonl` | 272 | Facts held out from training |
| `test_new.jsonl` | 139 | Later-added questions held out from training |
| `test.jsonl` | 492 | Combined seen and unseen test rows |

`data/qa/qa_raw.jsonl` stores canonical questions, answers, and source evidence. `paraphrases.jsonl` stores alternate wordings; `long_answers.json` stores expanded reference answers. The root-level `data/qa/*.jsonl` files contain the short-answer split.

## How the training example is built

1. `scripts/extract.py` reads the guidance PDFs and creates readable Markdown plus `data/chunks.jsonl`.
2. `scripts/figures.py`, `scripts/save_descriptions.py`, and `scripts/add_figures.py` create text descriptions for figures and add them to the source chunks.
3. `scripts/make_qa.py` creates table and prose QA pairs with evidence checks. `scripts/claude_batch.py` supports adding human-written pairs. `scripts/more_questions.py` asks for extra questions about the same facts, and `scripts/drop_held_out_siblings.py` removes any that touch held-out facts or copy a test question.
4. `scripts/paraphrase.py` creates alternate question wording. `scripts/expand_answers.py` expands answers using their source chunks.
5. `scripts/split_final.py` writes fact-aware training, validation, and test files.
6. `scripts/train.py` trains the adapter. `scripts/eval.py` and the evaluation utilities measure the results.

**Gold tables:** `data/gold/tables.json` holds all 31 tables, hand-checked cell by cell against the PDF pages. `extract.py` uses them in place of Docling's output, because merged cells and page breaks otherwise corrupt rows. `scripts/gold_tables.py check` verifies every gold number against the PDF text.

## Training method

QLoRA keeps the Qwen base weights frozen and learns a small LoRA adapter on selected attention and MLP layers. The base weights are loaded in 4-bit NF4 format to reduce GPU memory use; computation uses bfloat16. Training applies loss to answer tokens, not the prompt, and the v7 run gives digit-containing tokens three times the usual loss weight.

The final run completed 2,455 training steps, reached a best validation loss of 0.025, and took about 2.9 hours on an RTX 2050 with a peak of about 2.98 GiB of GPU memory.

To train again with the v7 settings:

```bash
.venv/bin/python scripts/train.py --data data/qa/long --out outputs_v7 --num-weight 3
```

The adapter, training log, and loss plot are written under `outputs_v7/`. The v7 training/validation curve is included as `outputs_v7/loss_curves.png`; the raw training log remains a local generated artifact. Back up the current adapter before retraining if you need to keep it. The script’s default numeric-token weight is 1; include `--num-weight 3` to reproduce the v7 weighting.

## Reproduce evaluation and error analysis

Generate base-versus-adapter metrics for all three test splits, then build the automatic error-analysis report:

```bash
for split in seen unseen new; do
  .venv/bin/python scripts/eval.py \
    --test "data/qa/long/test_${split}.jsonl" \
    --out outputs_v7 --tag "_${split}"
done
.venv/bin/python scripts/error_analysis.py
```

This writes the per-split answer CSVs and reports plus `outputs_v7/error_analysis.md`. The error analysis groups results by question kind, checks reference-number recall, and lists low-overlap examples for manual review; it does not label answers as correct or incorrect.

## Accuracy experiments

`outputs_v12a/comparison.md` compares v7, v11, v12a and v12b with one judge on the same frozen test questions. In short:
rebuilding the tables did not change accuracy, extra distinct questions per fact helped modestly (mean judge score 2.13 to
2.31, 17% to 19% judged correct), and decoding changes and short answers did not help. The closed-book 1.5B model
memorises its training questions (about 99% correct) but only about one in five answers to new questions is judged correct.
The v12 adapter was trained on every fact, held-out ones included, so it has no honest test score; expect roughly the v12a numbers on new questions. Both adapters are published as releases.

## Important files

| Path | Responsibility |
|---|---|
| `scripts/app.py` | Loads the base model and adapter; runs the local web app and scorecard |
| `scripts/train.py` | QLoRA fine-tuning and checkpoint selection |
| `scripts/eval.py` | Generates test answers and calculates evaluation metrics |
| `scripts/error_analysis.py` | Groups automatic metrics by question kind and finds low-overlap examples for review |
| `scripts/split_qa.py` | Shared system prompt and QA row helpers |
| `scripts/ui/` | App styles: layout, colors, and components |
| `data/chunks.jsonl` | Source text and figure-description chunks |
| `data/qa/long/` | Active v7 training, validation, and test examples |
| `outputs_v7/eval_report_*.md` | Automatic evaluation summaries by test split |
| `outputs_v7/error_analysis.md` | Reference-based error analysis with examples for review |
| `outputs_v7/loss_curves.png` | Training and validation loss across the v7 run |
| `requirements.txt` | Pinned Python dependencies |

## Rebuilding the source data

The 10 original OGMP PDFs (TGD1–TGD9 and Appendix A) are included in `OGMP docs/` with source attribution. To rebuild the extracted data, run the extraction and figure-preparation steps above; Tesseract OCR is needed for figure-text processing. The source page is the [CCAC OGMP technical-guidance library](https://www.ccacoalition.org/content/oil-and-gas-methane-partnership-technical-guidance-documents).

Generating QA pairs or expanded answers uses a Gemini-compatible API and requires `GEMINI_API_KEY` in a local `.env` file. Do not commit API keys. The prepared QA data is already included, so API access is not needed to run the app.

## Evaluation summaries

- `outputs_v7/eval_report_seen.md` — seen-split metrics
- `outputs_v7/eval_report_unseen.md` — unseen-split metrics
- `outputs_v7/eval_report_new.md` — new-question metrics
- `outputs_v7/error_analysis.md` — automatic analysis by question kind, number recall, and low-overlap examples
- `outputs_v7/loss_curves.png` — final training and validation loss curves
