# OGMP methane QA: fine-tuning a small LLM on oil and gas guidance

A domain question-answering assistant for oil and gas engineers, made by fine-tuning **Qwen2.5-1.5B-Instruct** with
**QLoRA** on the OGMP (Oil & Gas Methane Partnership) technical guidance documents. Fine-tuning only, no retrieval:
the model answers from what it learned.

## Status

Done: Docling extraction (269 chunks), a QA dataset of **5,026 rows** (text, tables, diagrams, photos, equations):
1,122 distinct question/answer pairs (written in chat, each checked against its source chunk) plus 3,904 rewordings,
split 70/20/10 by `scripts/split_final.py` into `data/qa/`:

| File | Rows | Content |
|---|---|---|
| `train.jsonl` | 3,536 (70.4%) | questions with their rewordings |
| `val.jsonl` | 1,001 (19.9%) | held-out rewordings of training questions (used for early stopping; measures recall) |
| `test_seen.jsonl` | 221 (52 distinct) | new questions about facts that also appear in training |
| `test_unseen.jsonl` | 268 (67 distinct) | facts removed from training entirely |
| `test.jsonl` | 489 (9.7%) | the two test sets together |

Training (`outputs_v3/`): 2,210 steps, 105 min, validation loss 2.94 to 0.023, no early stop. An earlier run that
validated on unseen facts overfitted (validation loss rose while training loss fell), which is why validation now uses
rewordings and generalization is measured on the two test sets.

Results (fine-tuned vs base; full tables in `outputs_v3/eval_report_*.md`, per-kind scores and error analysis in
`outputs_v3/error_analysis.md`):

| | Seen facts (221) | Unseen facts (268) |
|---|---|---|
| BLEU | 0.7 to 24.8 | 0.5 to 12.7 |
| ROUGE-L | 0.059 to 0.328 | 0.065 to 0.237 |
| Relevance | 0.654 to 0.751 | 0.666 to 0.706 |
| LLM judge (1-5, gemini-3.5-flash-lite) | 2.25 to 2.57 | 2.20 to 2.55 |
| Judged correct (4-5) | 20 to 63 of 221 | 18 to 62 of 268 |
| Answer length (words) | 183 to 14 | 198 to 19 |

Limits: only 1,122 distinct questions (rewordings come from a 1.7B model and are shallow), the test sets hold 52 and
67 distinct questions so error bars are wide, and there are only 5 equation rows in the unseen test set. The model
learns the style and some facts but often gives plausible, invented answers, and gives different answers to
rewordings of the same question. A second judge (gemini-3.5-flash) on the seen set was stricter (1.43 to 2.11) but
ranked the models the same way. Answers never hit the 1,024-token limit (0 of 489).

The previous version, with its data and results, is kept at git tag `v2-final` (`git checkout v2-final`); its trained
adapter is attached to the release `v2-adapter`.

## Setup

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Install the Tesseract OCR program (`sudo apt install tesseract-ocr`). Download the 10 OGMP technical guidance PDFs (TGD1 to TGD9 and Appendix A) from the CCAC OGMP page into `OGMP docs/`.
QA generation with Gemini needs `GEMINI_API_KEY=...` in a `.env` file (git-ignored); the generated pairs are
already in `data/qa/`, so this step is optional.

## Pipeline

| Stage | Script | Output |
|---|---|---|
| 0 | `scripts/smoke_test.py` | memory and speed check on a 4 GB GPU |
| 1 | `scripts/extract.py` | `data/chunks.jsonl`, `data/extracted/*.md`: text, footnotes and tables as clean sections (Docling) |
| 1 | `scripts/figures.py` | `data/figures/*.png`, `figures.json`: every captioned figure cropped, with its real text |
| 1 | `scripts/save_descriptions.py FILE` | `data/figures/descriptions.json`: hand-written descriptions, each number checked against the figure |
| 1 | `scripts/add_figures.py` | appends one chunk per described figure to `data/chunks.jsonl` |
| 2 | `scripts/make_qa.py` | `data/qa/qa_raw.jsonl`: evidence-checked QA pairs (table templates, an LLM, or written in chat via `claude_batch.py`); to be regenerated |
| 2 | `scripts/check_qa.py` | audit of every pair |
| 2 | `scripts/paraphrase.py` | `data/qa/paraphrases.jsonl`: question rewordings (Qwen3-1.7B) |
| 2 | `scripts/split_final.py` | `data/qa/`: train, validation, seen-fact test, unseen-fact test |
| 3 | `scripts/train.py` | `outputs_v3/adapter`, `train_log.jsonl`, `loss_curves.png` (about 105 min) |
| 4 | `scripts/eval.py --adapter outputs_v3/adapter --test data/qa/test_seen.jsonl --out outputs_v3 --tag _seen` (and `_unseen`), `scripts/judge_saved.py MODEL`, `scripts/error_analysis.py` | metrics, answers CSV, report, LLM judge scores, error analysis |
| 5 | `scripts/app.py` | Gradio app at http://127.0.0.1:7860 |

`split_qa.py` holds the shared system prompt and fact grouping used by stages 2 and later. `train.py` takes `--data data/qa --out outputs_v3`; `eval.py` takes the adapter, test file and output folder as shown above.

Every function has a docstring and the key lines are commented. `extract.py`, `make_qa.py` and `paraphrase.py`
test their own helpers on known cases each time they run, and `check_qa.py` audits every pair (a few known false
alarms remain: yes/no questions answered "Only briefly ...").

## How the PDFs are processed

- **Text, footnotes, tables (`extract.py`)**: Docling reads each PDF in reading order. Tables come from its cell grid:
  two-row headers are merged, and every row becomes one sentence (`Table 2.3: ...: Component: Valve; ...: 4.9.`);
  a row of identical cells is a section heading, empty label cells inherit from above, empty number cells never do.
  Footnotes are kept. Every table number is checked to exist in its PDF. Table 2.3 (merged service cells that Docling
  cuts apart) is replaced by a hand-verified copy in `data/gold/tables.json`. `scripts/check_tables.py` compares
  Docling's tables with PyMuPDF's, and `--verify` checks every PDF table row against the chunks (numbers in order,
  and the row's labels): 111 of 111 rows.
- **Page header**: found as the words most pages begin with, removed everywhere (also where Docling glued it to a
  heading) and kept once per document. The "Page N of M" footer is dropped. The Docling conversion is cached in
  `data/docling_cache/` (git-ignored).
- **Diagrams and photos (`figures.py`, `save_descriptions.py`, `add_figures.py`)**: 41 captioned figures and exhibits
  plus 5 extras listed in `data/figures/extra_figures.json` (3 plain-captioned figures, 2 equations stored as pictures)
  are cropped to images and described in text. The descriptions were written from the images and each number in one
  must appear in the figure's caption, real text or OCR text (Tesseract). A local vision model (Qwen2.5-VL-3B) was
  tested first and rejected: it made confident technical errors that no automatic check caught.
- **Chunks**: text is grouped by heading, small sections merged (< 120 tokens), big ones split (> 500 tokens), counted
  with the Qwen tokenizer; the introduction repeated in every document is kept once. Result: 269 chunks (223 text,
  46 figures and equations).

## The app

```bash
cd scripts && ../.venv/bin/python app.py
```

Then open http://127.0.0.1:7860. Ask a question: the fine-tuned answer appears first, then the base answer, side by
side. If the question matches one in the checked dataset (embedding similarity of 0.85 or more), that pair's answer
from the PDF is the reference, and a scorecard shows BLEU, ROUGE-L, relevance, grounding and answer length for each
model, the better score of each row highlighted. Otherwise the app says there is no reference and shows only
grounding (closeness to the OGMP text, not correctness). Answers that hit the 1,024-token limit are labelled as cut off,
and a failed generation shows an error message. The page style is in `scripts/ui/` (`tokens.css`, `base.css`, `app.css`).

## Training setup

4-bit NF4 base with double quantisation, bf16 compute, LoRA r=16 / alpha=32 on all attention and MLP projections
(18.5M trainable parameters, 1.2%), loss on answer tokens only, AdamW 2e-4 with cosine schedule, early stopping on
validation loss. Sequence length 256.
The run completed all 2,210 steps (best validation loss 0.023, base model 2.936). Peak GPU memory 2.10 GiB,
105 minutes on an RTX 2050. Sequence length 256 covers all QA examples.
