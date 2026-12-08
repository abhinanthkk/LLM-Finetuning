# OGMP methane QA: fine-tuning a small LLM on oil and gas guidance

A domain question-answering assistant for oil and gas engineers, made by fine-tuning **Qwen2.5-1.5B-Instruct** with
**QLoRA** on the OGMP (Oil & Gas Methane Partnership) technical guidance documents. Fine-tuning only, no retrieval:
the model answers from what it learned.

## Final model

**v7 is the shipped model** (`outputs_v7/adapter`): closed-book QLoRA on the long answers, no retriever. On the 628
test questions it is judged correct (score >= 4 of 5) on **29%** (seen 31%, unseen 29%, new 25%). The retrieval
experiments (v9, v10) reach 88% but depend on the retriever; they are kept for comparison only.

Run it with `python scripts/app.py` and open http://127.0.0.1:7860. The adapter weights are attached to the release
[`v7-adapter`](https://github.com/abhinanthkk/LLM-Finetuning/releases/tag/v7-adapter); unzip them into `outputs_v7/adapter/`.
Retraining takes about 2.9 h on the 4 GB GPU (`scripts/train.py`, see the pipeline below).

## Status

Done: Docling extraction (269 chunks), a QA dataset of **5,026 rows** (text, tables, diagrams, photos, equations):
1,122 distinct question/answer pairs (written in chat, each checked against its source chunk) plus 3,904 rewordings,
split 70/20/10 by `scripts/split_final.py` into `data/qa/` (short answers) and `data/qa/long/` (50 to 93 word answers, same rows):

| File | Rows | Content |
|---|---|---|
| `train.jsonl` | 3,536 (70.4%) | questions with their rewordings |
| `val.jsonl` | 1,001 (19.9%) | held-out rewordings of training questions (used for early stopping; measures recall) |
| `test_seen.jsonl` | 221 (52 distinct) | new questions about facts that also appear in training |
| `test_unseen.jsonl` | 268 (67 distinct) | facts removed from training entirely |
| `test.jsonl` | 489 (9.7%) | the two test sets together |

**Answer format: long answers (`data/qa/long/`).** Reference answers were only about 18 words, so the first model answered in
14 to 19 words. `scripts/expand_answers.py` rewrote all 1,122 answers as 50 to 93 words (mean 64) using only the source
chunk (Gemini; every number must be in the chunk or the question; one answer was written by hand). The same split is
written to `data/qa/long/` by `split_final.py --long`, and the model is trained on it: 2,210 steps, 157 min, validation
loss 2.79 to 0.021, 2.98 GiB peak GPU. Its answers average 63 words, 93% have 50 words or more, and none of the 489 test
answers hit the 1,024-token limit.

| Fine-tuned vs base | Seen facts (221) | Unseen facts (268) |
|---|---|---|
| BLEU | 2.9 to 24.5 | 2.4 to 15.8 |
| ROUGE-L | 0.153 to 0.361 | 0.150 to 0.278 |
| Relevance | 0.806 to 0.855 | 0.822 to 0.852 |
| LLM judge (1-5, gemini-3.5-flash-lite) | 1.98 to 2.69 | 2.15 to 2.50 |
| Judged correct (4-5) | 12 to 60 of 221 | 25 to 50 of 268 |
| Answer length (words) | 183 to 63 | 198 to 63 |

BLEU and ROUGE-L are scored against the long references, so they cannot be compared with the short-answer runs. The judge
score can: the short-answer model (`outputs_v3/`) scored 2.57 / 2.55 (63 and 62 judged correct), so the longer answers
cost no quality on seen facts and a little on unseen facts. Per-kind scores and error analysis are in
`outputs_v5/error_analysis.md`: text and diagram answers are best on seen facts, tables are the best kind on unseen
facts (judge 3.23), and the model often copies a table-row answer in the right form with a wrong number (seen tables:
ROUGE-L 0.57, 1 of 18 judged correct). Equation rows are too few (5) to score.

Other runs, kept for comparison: `outputs_v3/` (short answers, 5 epochs; validation loss 2.94 to 0.023; judge 2.57 /
2.55) and `outputs_v4/` (short answers plus the chunk text as plain-text training examples, 3 epochs at 1e-4, dropout
0.1): it scored slightly lower on seen facts (ROUGE-L 0.290 vs 0.328) and the same on unseen facts, so reading the text
did not help. An earlier run that validated on unseen facts overfitted, which is why validation now uses rewordings
and generalization is measured on the two test sets.

Limits: only 1,122 distinct questions (rewordings come from a 1.7B model and are shallow), the test sets hold 52 and
67 distinct questions so error bars are wide, and the longer answers add detail that is true to the chunk but not always
about the question. The model often gives plausible, invented answers to facts it has not seen. A second judge
(gemini-3.5-flash) on the short-answer seen set was stricter (1.43 to 2.11) but ranked the models the same way.

The previous version, with its data and results, is kept at git tag `v2-final` (`git checkout v2-final`); its trained
adapter is attached to the release `v2-adapter`.

## Update: leak fix, new questions, v6

- **Leak fix.** 16 of 67 unseen-fact test pairs had at least half of their source sentence copied into training answers
  (the long answers were written from whole chunks). Held-out sentences are now removed from the chunk before answers
  are expanded; overlap is down to 1 of 98 (`scripts/leak_check.py`). The split is frozen in `data/qa/split_frozen.json`.
- **151 new hand-written questions** (1,273 in total, 5,683 rows); 32 are held out as a third test set `test_new`
  (31 distinct questions, 136 rows) that no earlier model saw. Train 3,926, validation 1,132, test 489 + 136.
- **v6** (`outputs_v6/`, same settings as v5, trained on the larger set: 2,455 steps, about 2.5 h of training on the 4 GB GPU (the log shows 11 h wall clock because the machine was suspended for a while),
  validation loss 0.024). Adapter weights are not in git; the shipped adapter is attached to the release `v7-adapter`,
  and `v10-adapter` is the retrieval experiment.

| Fine-tuned answers, judge 1-5 (gemini-3.5-flash-lite) | v5 | v6 |
|---|---|---|
| seen facts (52 questions) | 2.69 | 2.80 |
| unseen facts (67) | 2.50 | 2.46 |
| new questions (31) | 2.38 | 2.77 |

On the old test sets v6 equals v5 within noise (the judge scored the unchanged base model 1.98 in one run and 2.21 in
another, so differences under 0.2 mean nothing). On the new questions v6 is better (judge +0.39, term recall 0.26 to
0.34), but there are only 31 of them and number recall did not improve. Details: `outputs_v6/comparison.md`,
`rescore.md` (confidence intervals by question). A manual check of 30 answers found 20% correct, 27% partly correct and
53% wrong (wrong numbers, invented content, wrong figure descriptions): the model is a fluent domain assistant, not a
reliable source of numbers. Always check against the PDF.

`train.py` now computes the answer loss in chunks with checkpointing (peak GPU 1.86 GiB instead of about 2.9) and sets
the memory allocator option itself. The app matches a question to a reference when similarity is 0.88 or more and the
subject words agree.

### v7 (final): number tokens weighted in the loss (v8 tried: see below)

`train.py --num-weight 3` counts every token that contains a digit three times in the training loss (validation loss
stays unweighted). Same data and settings as v6; 2,455 steps, 2.9 h, validation loss 0.025.

| Fine-tuned answers, judge 1-5 | v5 | v6 | v7 |
|---|---|---|---|
| seen facts (52 questions) | 2.69 | 2.80 | 2.87 |
| unseen facts (67) | 2.50 | 2.46 | 2.87 |
| new questions (31) | 2.38 | 2.77 | 2.82 |
| judged correct (4-5), seen / unseen / new | 60 / 50 / 16 | 50 / 41 / 24 | 68 / 79 / 35 |

The unseen-fact gain is not judge drift (the base model scored 2.41 and 2.40 in the two runs). Number recall on seen
facts did not change (0.32 to 0.34) and is still low (about 0.3 seen, 0.1 on new questions): the model remains an
assistant whose numbers must be checked against the PDF. `outputs_v7/comparison.md` has the numbers; the app loads
`outputs_v7/adapter` by default; the weights are attached to the release `v7-adapter`.

**v8 (not adopted).** Weakest section on v7 was diagrams (23% judged correct, tables 47%). I wrote 31 more diagram and
photo pairs (second angles on the figure descriptions; the descriptions were already queried sentence by sentence, so
there was little new to ask) and retrained with the v7 settings. Diagrams rose to 34% judged correct but photos fell
from 34% to 20%, and the overall scores are level with v7 (judge 2.81 / 2.91 / 2.72 against 2.87 / 2.87 / 2.81), within
judge noise. v7 remains the final model; see `outputs_v8/comparison.md`.

## Update: fewer refusals, reranked retriever, v10 (retrieval experiment)

v9 refused too often: on the unseen test set it refused 13 questions whose right chunk was in the prompt. v10 keeps the
retrieval design but trains with 5% refusal rows instead of 15% (197 of 4,011), and each refusal row now shows chunks from a
different document than the right one. Retrieval also got a cross-encoder reranker (BAAI/bge-reranker-base over the top 10
hybrid candidates; 0.7 x reranker + 0.3 x hybrid): the right chunk is in the top 2 for 86.6% of test questions (was 82.6%),
misses 109 -> 84. 1,500 steps, 15,753 s, best val loss 0.094. Results on the same 628 test questions (judge >= 4 of 5):

| | v9, hybrid retriever | v10, hybrid retriever | v10, reranked retriever |
|---|---|---|---|
| All | 82% | 86% | **88%** |
| Text (379) | 80% | 83% | 87% |
| Diagram / photo / table | 86 / 91 / 74% | 89 / 91 / 88% | 89 / 91 / 89% |
| Unseen test set (268) | 81% | 89% | 91% |
| Right chunk retrieved | 92% | 95% | 94% |
| Right chunk missed | 31% | 43% | 51% |
| Wrong refusals (right chunk present) | 18 | 2 | 0 |
| Refusals on the 150 no-answer questions | 69% | 50% | not run |

- The trade-off: fewer refusals when the answer is not in the excerpts (69% -> 50% of no-answer questions); the base model refuses 8%.
- The base model given the same excerpts scores about 83%, so retrieval is still most of the gain over the no-excerpt v7 (about 30%);
  v10 is 3 to 5 points above it. One seed, one small judge (noise about 0.2 points of the mean); the differences between v9 and
  v10 are larger than that but have no confidence intervals.
- `python scripts/app.py --rag` now uses v10 and the reranker.

## Update: retrieval (RAG) + refusal training, v9

The project is now fine-tuning **plus retrieval**. `scripts/rag.py` finds the top-2 guidance chunks (hybrid: bge-small
dense + 0.5 x TF-IDF; the right chunk is in the top 2 for 83% of test questions). v9 was trained on prompts that hold
those excerpts (85% with the right chunk, 15% with only wrong chunks and a fixed refusal answer "The retrieved guidance
excerpts do not contain the answer to this question."). 1,500 steps, 15,571 s, best val loss 0.132. Full table:
`outputs_v9/comparison.md`.

| Questions judged correct (score >= 4 of 5), same test questions | v7, no excerpts | Base + excerpts | v9 + excerpts |
|---|---|---|---|
| All (628) | ~30% | 82% | 82% |
| Text (379) | ~27% | 83% | 80% |
| Diagram / photo / table | 23 / 34 / 47% | 82 / 76 / 82% | 86 / 91 / 74% |

- Text accuracy went from about 27% to about 80%, but **the gain comes from retrieval**: the base model given the same
  excerpts scores the same. Fine-tuning on top does not raise overall accuracy (92% vs 91% when the right chunk is
  retrieved, within noise; worse on tables, better on photos).
- Fine-tuning adds the refusal: when the right chunk is removed, v9 refuses 103 of 150 (69%), the base model 12 (8%).
  It refuses wrongly on 3% of questions whose right chunk was retrieved. When retrieval misses (17% of questions), v9
  is correct on 31% and refuses on 65%.
- Limits: the judge is one small model (noise about 0.2); no second seed; the retriever is the ceiling (a miss means no answer).
- Run it: `python scripts/app.py --rag` (v9 adapter, shows answers from both models given the same excerpts; not smoke-tested in the browser).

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
| 2 | `scripts/expand_answers.py MODEL` | `data/qa/long_answers.json`: 50 to 100 word answers from the chunk |
| 2 | `scripts/split_final.py` (`--long` for the long answers) | `data/qa/`: train, validation, seen-fact test, unseen-fact test |
| 3 | `scripts/train.py` | `outputs_v7/adapter`, `train_log.jsonl`, `loss_curves.png` (about 157 min with `--data data/qa/long --out outputs_v5 --max-len 288`) |
| 4 | `scripts/eval.py --adapter outputs_v3/adapter --test data/qa/test_seen.jsonl --out outputs_v3 --tag _seen` (and `_unseen`), `OUTD=outputs_v5 scripts/judge_saved.py MODEL`, `OUTD=outputs_v5 DATA=data/qa/long scripts/error_analysis.py` | metrics, answers CSV, report, LLM judge scores, error analysis |
| 5 | `scripts/app.py` | Gradio app at http://127.0.0.1:7860 |

`split_qa.py` holds the shared system prompt and fact grouping used by stages 2 and later. `train.py` takes `--data data/qa/long --out outputs_v5`; `eval.py` takes the adapter, test file and output folder as shown above.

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
cd scripts && ../.venv/bin/python app.py          # v7, closed-book (the shipped model)
cd scripts && ../.venv/bin/python app.py --rag    # v10 + reranker (retrieval experiment)
```

The adapter is not in git: download `v7-adapter.zip` from the release and unzip it so that
`outputs_v7/adapter/adapter_model.safetensors` exists.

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
The final run completed all 2,210 steps (best validation loss 0.021, base model 2.786). Peak GPU memory 2.98 GiB,
157 minutes on an RTX 2050, with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (without it the long answers ran out of memory). Sequence length 288.
