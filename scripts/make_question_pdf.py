"""Writes a PDF with 100 questions mixed from all splits, each with its split and the expected (reference) answer."""
import html
import json
import random
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
RAG = ROOT / "data/qa/rag"
REFUSAL = "The retrieved guidance excerpts do not contain the answer to this question."
SPLITS = [("train", "train", 25), ("val_full", "validation", 15), ("test_seen", "test: seen", 20),
          ("test_unseen", "test: unseen", 25), ("test_new", "test: new", 15)]
raw = {p["id"]: p for p in map(json.loads, open(ROOT / "data/qa/qa_raw.jsonl", encoding="utf-8"))}
rng = random.Random(2026)
picked = []
for fname, label, n in SPLITS:
    rows = [json.loads(l) for l in open(RAG / f"{fname}.jsonl", encoding="utf-8")]
    rows = [r for r in rows if r["completion"][0]["content"] != REFUSAL and r["base_id"] in raw]
    rng.shuffle(rows)
    seen_ids = set()
    for r in rows:                                   # one wording per base question, so no two items ask the same thing
        if r["base_id"] in seen_ids or len(seen_ids) >= n:
            continue
        seen_ids.add(r["base_id"])
        picked.append((label, r["kind"], r["prompt"][-1]["content"].split("Question: ")[-1], raw[r["base_id"]]["answer"], r["doc"]))
rng.shuffle(picked)
assert len(picked) == 100, len(picked)
E_ = html.escape
items = "".join(
    f"<div class='q'><p class='h'><b>{i}.</b> <span class='tag'>{E_(sp)}</span> <span class='kind'>{E_(kind)} | {E_(doc)}</span></p>"
    f"<p><b>Q:</b> {E_(q)}</p><p><b>Expected answer:</b> {E_(a)}</p></div>"
    for i, (sp, kind, q, a, doc) in enumerate(picked, 1))
counts = {l: sum(1 for p in picked if p[0] == l) for _, l, _ in SPLITS}
doc = f"""<h1>OGMP methane QA: 100 test questions with expected answers</h1>
<p>Questions are mixed from all splits: {', '.join(f'{k} {v}' for k, v in counts.items())}. Train and validation
questions were seen in training (a different wording of the same fact may have been); test: seen = new wording of a trained
fact; test: unseen = evidence held out of training; test: new = questions written after the first split.
Expected answers are the short reference answers from the dataset (data/qa/qa_raw.jsonl); the model's answers are longer,
so check that the facts and numbers match, not the wording.</p>{items}"""
css = ("body{font-family:sans-serif;font-size:10pt} h1{font-size:16pt} .q{margin:0 0 9pt 0;border-top:0.5pt solid #bbb;padding-top:4pt}"
       " p{margin:2pt 0} .tag{background:#e6eef7;padding:1pt 4pt;font-weight:bold} .kind{color:#666;font-size:8.5pt}")
out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "outputs_v10/test_questions_100.pdf")
w = pymupdf.DocumentWriter(str(out))
story = pymupdf.Story(doc, user_css=css)
mediabox = pymupdf.paper_rect("a4")
where = mediabox + (50, 50, -50, -50)
more = True
while more:
    dev = w.begin_page(mediabox)
    more, _ = story.place(where)
    story.draw(dev)
    w.end_page()
w.close()
print(out, counts, pymupdf.open(out).page_count, "pages")
