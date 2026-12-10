# OGMP Methane QA

A local question-answering assistant for oil-and-gas methane guidance. The project fine-tunes **Qwen2.5-1.5B-Instruct** with **QLoRA** on checked OGMP question-and-answer examples. The model answers from memory: it is closed-book, with no retrieval or reranking.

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

Download `adapter.zip` from the [latest release](https://github.com/abhinanthkk/LLM-Finetuning/releases/latest) and extract it into the repository:

```bash
unzip adapter.zip -d outputs_final
.venv/bin/python scripts/app.py
```

Open **http://127.0.0.1:7860**. The app shows an answer from the base model and an answer with the OGMP adapter, side by side. When a question matches a checked question in the dataset, it also displays BLEU, ROUGE-L and a relevance score (1–5) against the reference answer. Relevance is graded by a language model reached through an API: set `NVIDIA_API_KEY` or `GEMINI_API_KEY` in `.env` (choose the model with `JUDGE_MODEL`, or `off` to turn it off), and note that the question, the reference and both answers are sent to that service. Without a key the relevance row is left out. The scorecard is a diagnostic aid; it does not certify that an answer is correct.

## System flow

```text
OGMP guidance PDFs
        ↓
Extract and prepare text, tables, figures, and descriptions
        ↓
Build evidence-checked QA pairs → extra questions → long answers → fact-safe splits
        ↓
QLoRA fine-tuning → adapter
        ↓
Local Gradio app and held-out evaluation
```

## Evaluation results

A run of the same recipe, trained **without** the held-out facts, answered **631 held-out question rows** with both the base model and the fine-tuned model (same weights, adapter off or on). Every answer was graded 1–5 against the reference by an LLM judge (NVIDIA nemotron-3-ultra, thinking off; answers of both models shuffled together so the judge cannot tell them apart) and scored with text-overlap metrics. Each cell shows base → fine-tuned.

| Test split | Rows | Judged correct (≥4) | Judged poor (≤2) | Mean judge (1–5) | ROUGE-L F1 | BLEU (sentence mean) | Semantic similarity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Seen facts | 220 | 3.6% → **32.3%** | 86.8% → 55.9% | 1.83 → **2.70** | 0.157 → **0.356** | 3.5 → **20.7** | 0.808 → 0.868 |
| Unseen facts | 272 | 4.8% → **17.3%** | 91.5% → 75.0% | 1.75 → **2.20** | 0.153 → **0.276** | 3.3 → **12.5** | 0.829 → 0.858 |
| New questions | 139 | 0.7% → **19.4%** | 94.2% → 64.0% | 1.68 → **2.32** | 0.131 → **0.211** | 1.8 → **6.3** | 0.823 → 0.833 |
| **All** | **631** | 3.5% → **23.0%** | 90.5% → 65.9% | 1.76 → **2.40** | 0.150 → **0.290** | 3.0 → **14.0** | 0.821 → 0.856 |

Fine-tuned answers are also much shorter and closer to the reference style: about 71 words on average against 200 for the base model. The full per-split reports (with 95% bootstrap confidence intervals for the base-to-fine-tuned change) and the error analysis are in [`results/`](results/): `eval_report_seen.md`, `eval_report_unseen.md`, `eval_report_new.md` and `error_analysis.md`. In the error analysis, "relevance" is the embedding cosine; the judge score is in the evaluation reports.

The model reproduces the questions it was trained on almost word for word (about 99% judged correct), but only about one in five answers to new questions is judged correct, and wrong answers read as confidently as right ones. Exact numbers are the weakest point: the share of reference numbers that reappear in the answer is 0.43 for seen facts, 0.28 for unseen facts and 0.01 for new questions. The judge is strict, it is a language model and so varies slightly from run to run (an earlier evaluation of the same adapter gave 19.0% judged correct overall), and the test set is small (52, 67 and 31 distinct questions), so treat differences of a few points as noise. Verify technical claims, and especially numbers, against the official guidance.

The adapter in the release was trained on every fact, held-out ones included, so it has no held-out score of its own; expect about the numbers above on new questions.

## Data

The prepared corpus contains **269 text chunks**, **3,198 canonical QA pairs**, and **4,506 alternate question wordings** (1,882 of the pairs are extra, distinct questions about the same facts and have no rewordings), built from the hand-checked tables. The held-out run trains on `data/qa/long/`:

| File | Rows | Use |
|---|---:|---|
| `train.jsonl` | 5,535 | Adapter training examples |
| `val.jsonl` | 1,538 | Checkpoint selection and early stopping |
| `test_seen.jsonl` | 220 | Different phrasings of facts present in training |
| `test_unseen.jsonl` | 272 | Facts held out from training |
| `test_new.jsonl` | 139 | Later-added questions held out from training |

`data/qa/qa_raw.jsonl` stores canonical questions, answers, and source evidence. `paraphrases.jsonl` stores alternate wordings; `long_answers.json` stores expanded reference answers.

## How the training example is built

1. `scripts/extract.py` reads the guidance PDFs and creates readable Markdown plus `data/chunks.jsonl`.
2. `scripts/figures.py`, `scripts/save_descriptions.py`, and `scripts/add_figures.py` create text descriptions for figures and add them to the source chunks.
3. `scripts/make_qa.py` creates table and prose QA pairs with evidence checks. `scripts/claude_batch.py` supports adding human-written pairs. `scripts/more_questions.py` asks for extra questions about the same facts, and `scripts/drop_held_out_siblings.py` removes any that touch held-out facts or copy a test question.
4. `scripts/paraphrase.py` creates alternate question wording. `scripts/expand_answers.py` expands answers using their source chunks.
5. `scripts/split_final.py` writes fact-aware training, validation, and test files.
6. `scripts/train.py` trains the adapter. `scripts/eval.py` and the evaluation utilities measure the results.

**Gold tables:** `data/gold/tables.json` holds all 31 tables, hand-checked cell by cell against the PDF pages. `extract.py` uses them in place of Docling's output, because merged cells and page breaks otherwise corrupt rows. `scripts/gold_tables.py check` verifies every gold number against the PDF text.

## Training method

QLoRA keeps the Qwen base weights frozen and learns a small LoRA adapter on selected attention and MLP layers. The base weights are loaded in 4-bit NF4 format to reduce GPU memory use; computation uses bfloat16. Training applies loss to answer tokens, not the prompt, and gives digit-containing tokens three times the usual loss weight.

The release adapter trained for 3,250 steps (early stopped), reached a best validation loss of 0.031, and took about 6 hours on an RTX 2050 with a peak of about 1.9 GiB of GPU memory. Its curve is `outputs_final/loss_curves.png`.

To train it again (every fact in training, no held-out test):

```bash
.venv/bin/python scripts/split_final.py --all-train     # writes data/qa/long_all/
.venv/bin/python scripts/train.py --data data/qa/long_all --out outputs_final --num-weight 3
```

The adapter, training log, and loss plot are written under `outputs_final/`. The script's default numeric-token weight is 1; include `--num-weight 3` to use the weighting above.

## Reproduce evaluation and error analysis

To measure accuracy honestly, train on the split with facts held out, then score the three test splits:

```bash
.venv/bin/python scripts/train.py --data data/qa/long --out outputs_heldout --num-weight 3
for split in seen unseen new; do
  .venv/bin/python scripts/eval.py \
    --adapter outputs_heldout/adapter \
    --test "data/qa/long/test_${split}.jsonl" \
    --out outputs_heldout --tag "_${split}" --judge MODEL
done
OUTD=outputs_heldout .venv/bin/python scripts/error_analysis.py
```

`--judge` takes a Gemini model name, or `nim:<model>` to use NVIDIA's API (set `GEMINI_API_KEY` or `NVIDIA_API_KEY` in `.env`). Add `--skip-base` to `eval.py` to skip the base model's answers, but the error analysis needs them. This writes the per-split answer CSVs and reports plus `outputs_heldout/error_analysis.md`; the committed copies of the reports are in `results/`. The error analysis groups results by question kind, checks reference-number recall, and lists low-overlap examples for manual review; it does not label answers as correct or incorrect.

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
| `data/qa/long/` | Training, validation, and test examples |
| `outputs_final/loss_curves.png` | Training and validation loss of the release adapter |
| `results/` | Base vs fine-tuned evaluation reports per test split and the error analysis |
| `requirements.txt` | Pinned Python dependencies |

## Rebuilding the source data

The 10 original OGMP PDFs (TGD1–TGD9 and Appendix A) are included in `OGMP docs/` with source attribution. To rebuild the extracted data, run the extraction and figure-preparation steps above; Tesseract OCR is needed for figure-text processing. The source page is the [CCAC OGMP technical-guidance library](https://www.ccacoalition.org/content/oil-and-gas-methane-partnership-technical-guidance-documents).

Generating QA pairs, extra questions or expanded answers uses a Gemini-compatible API and requires `GEMINI_API_KEY` in a local `.env` file; a model name starting `nim:` uses NVIDIA's API with `NVIDIA_API_KEY` instead. Do not commit API keys. The prepared QA data is already included, so API access is not needed to run the app.
