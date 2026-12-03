# OGMP methane QA: fine-tuning a small LLM on oil and gas guidance

A domain question-answering assistant for oil and gas engineers, made by fine-tuning **Qwen2.5-1.5B-Instruct** with
**QLoRA** on the OGMP (Oil & Gas Methane Partnership) technical guidance documents. Fine-tuning only, no retrieval:
the model answers from what it learned.

## Status

The project is being rebuilt with a new extraction method (layout-aware text and table extraction, plus
diagrams and images turned into text), so `data/` and `outputs_v2/` are regenerated from scratch.

The previous version, with its data and results (fine-tuned model 32 / 14 / 24 correct / partial / wrong on 70
reworded test questions, base model 0 / 4 / 66), is kept at git tag `v2-final`
(`git checkout v2-final`); its trained adapter is attached to the release `v2-adapter`.

## Setup

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Download the 10 OGMP technical guidance PDFs (TGD1 to TGD9 and Appendix A) from the CCAC OGMP page into `OGMP docs/`.
QA generation with Gemini needs `GEMINI_API_KEY=...` in a `.env` file (git-ignored); the generated pairs are
already in `data/qa/`, so this step is optional.

## Pipeline

| Stage | Script | Output |
|---|---|---|
| 0 | `scripts/smoke_test.py` | memory and speed check on a 4 GB GPU |
| 1 | `scripts/extract.py` | `data/chunks.jsonl`, `data/extracted/*.md`: PDF text and tables as clean sections |
| 2 | `scripts/make_qa.py --from-cache` | `data/qa/qa_raw.jsonl`: 714 evidence-checked QA pairs (table templates, Gemini, written in chat via `claude_batch.py`) |
| 2 | `scripts/check_qa.py` | audit of every pair |
| 2 | `scripts/paraphrase.py` | `data/qa/paraphrases.jsonl`: question rewordings (Qwen3-1.7B) |
| 2 | `scripts/select_v2.py`, `scripts/build_v2.py` | `data/qa_v2/`: train, validation, seen-fact test, unseen-fact test |
| 3 | `scripts/train.py` | `outputs_v2/adapter`, `train_log.jsonl`, `loss_curves.png` (about 85 min) |
| 4 | `scripts/eval.py` (and `--test data/qa_v2/test_unseen.jsonl --tag _unseen`) | metrics, answers CSV, report |
| 5 | `scripts/app.py` | Gradio app at http://127.0.0.1:7860 |

`split_qa.py` holds the shared system prompt and fact grouping used by stages 2 and later. `train.py` and `eval.py`
default to the final dataset and adapter (`data/qa_v2`, `outputs_v2`), so both run without arguments.

Every function has a docstring and the key lines are commented. `extract.py`, `make_qa.py` and `paraphrase.py`
test their own helpers on known cases each time they run, and `check_qa.py` audits all 714 pairs (4 known false
alarms remain: yes/no questions answered "Only briefly ...").

## How the PDFs are processed (`extract.py`)

- **Text**: PyMuPDF gives every word with its font, size and position. Lines above y = 80 or below y = 735 (header,
  page footer) and text under 9.5 pt (footnotes) are dropped; subscripts (CO2) and unit exponents (m3) are kept.
  Bold lines become section headings; Figure/Table captions are kept.
- **Tables**: `find_tables()` gives the grid, each cell is read from its own box, two-row headers are merged,
  footnote letters removed, and every row becomes one sentence (`Table 2.3: ...: Component: Valve; ...: 4.9.`).
  Empty label cells inherit from the row above; empty number cells never do.
- **Images and diagrams**: not extracted. Their regions are found so that labels inside them are dropped; captions stay.
- **Chunks**: text is grouped by heading, small sections merged (< 120 tokens), big ones split (> 500 tokens),
  counted with the Qwen tokenizer; the introduction repeated in every document is kept once.
  Result: 168 chunks, 66,132 tokens.

## The app

```bash
cd scripts && ../.venv/bin/python app.py
```

Then open http://127.0.0.1:7860. Ask a question: the fine-tuned answer appears first, then the base answer, side by
side. If the question matches one in the checked dataset (embedding similarity of 0.85 or more), that pair's answer
from the PDF is the reference, and a scorecard shows BLEU, ROUGE-L, relevance, grounding and answer length for each
model, the better score of each row highlighted. Otherwise the app says there is no reference and shows only
grounding (closeness to the OGMP text, not correctness). Answers that hit the 256-token limit are labelled as cut off,
and a failed generation shows an error message. The page style is in `scripts/ui/` (`tokens.css`, `base.css`, `app.css`).

## Training setup

4-bit NF4 base with double quantisation, bf16 compute, LoRA r=16 / alpha=32 on all attention and MLP projections
(18.5M trainable parameters, 1.2%), loss on answer tokens only, AdamW 2e-4 with cosine schedule, early stopping on
validation loss. Sequence length 256: QA examples are at most 195 tokens; 13 of the 563 document passages are cut.
The run stopped early at step 1,500 (best validation loss 0.118, base model 2.867). Peak GPU memory 2.84 GiB,
85 minutes on an RTX 2050.
