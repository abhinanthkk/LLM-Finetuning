"""Web app (Gradio): answers a question with the base and the fine-tuned model side by side, and scores both
against the closest question in the checked QA dataset when one exists."""
import argparse
import html
import json
import os
import re
from pathlib import Path

import gradio as gr
import sacrebleu
import torch
from peft import PeftModel
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from make_qa import load_env
from eval import judge as llm_judge     # the same blind 1-5 grader used for the evaluation
from split_qa import SYSTEM

ROOT = Path(__file__).resolve().parent.parent
load_env()                              # the API keys for the grader come from .env
# LLM judge for the scorecard: JUDGE_MODEL, else NVIDIA if its key is set, else Gemini if its key is set. "off" turns it off.
# The question, the reference and both answers are sent to that service.
JUDGE = os.environ.get("JUDGE_MODEL") or ("nim:nvidia/nemotron-3-ultra-550b-a55b" if os.environ.get("NVIDIA_API_KEY")
                                          else "gemini-3.5-flash-lite" if os.environ.get("GEMINI_API_KEY") else "off")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MATCH = 0.88   # hand rewordings of dataset questions score 0.83-0.97; an unrelated question once matched at 0.86, so a word check backs this up
STOP = set("what which when where how why does do the for and with from that this about according guidance ogmp explain could would should used use are is of in to a an".split())


def same_subject(user_q, known_q):
    """At least half of the content words of the user's question (4+ letters, stop words dropped) appear in the matched question."""
    words = lambda t: {w[:6] for w in re.findall(r"[a-z0-9][a-z0-9.-]{3,}", t.lower())} - {w[:6] for w in STOP}
    a, b = words(user_q), words(known_q)
    return not a or len(a & b) / len(a) >= 0.5

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", default="outputs_final/adapter", help="LoRA adapter folder")
ap.add_argument("--share", action="store_true", help="also create a public gradio.live link")
args = ap.parse_args()

# load the 4-bit base model once with the LoRA adapter on top; the base answer switches the adapter off
tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "left"
base = AutoModelForCausalLM.from_pretrained(MODEL, device_map={"": 0}, dtype=torch.bfloat16,
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16))
model = PeftModel.from_pretrained(base, str(ROOT / args.adapter)).eval()

# embeddings of every known question wording, to find a reference answer for the scorecard (nothing is read from the documents)
emb = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda")
rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
pairs = [json.loads(l) for l in open(ROOT / "data/qa/qa_raw.jsonl", encoding="utf-8")]
long = json.loads((ROOT / "data/qa/long_answers.json").read_text(encoding="utf-8"))   # the model is trained on these 50-100 word answers
for p in pairs:
    p["answer"] = long.get(p["id"], p["answer"])
para = {r["id"]: r["paraphrases"] for r in map(json.loads, open(ROOT / "data/qa/paraphrases.jsonl", encoding="utf-8"))}
known_q, known_pair = [], []
for p in pairs:
    for q in [p["question"]] + para.get(p["id"], []):
        known_q.append(q)
        known_pair.append(p)
Q_EMB = emb.encode(known_q, normalize_embeddings=True, convert_to_tensor=True)


@torch.no_grad()
def generate(question, adapter_on):
    """Greedy answer to one question, from the fine-tuned model (adapter on) or the base model (adapter off).
    An answer that hits the 1024-token limit without finishing gets a trailing "…"."""
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to("cuda")
    run = lambda: model.generate(**enc, max_new_tokens=1024, do_sample=False, temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.pad_token_id)
    if adapter_on:
        out = run()
    else:
        with model.disable_adapter():
            out = run()
    new = out[0][enc["input_ids"].shape[1]:]
    text = tok.decode(new, skip_special_tokens=True).strip()
    return text + ("\u2009\u2026" if tok.eos_token_id not in new.tolist() and len(new) >= 1024 else "")


def metrics(question, answers, ref):
    """Rows of (name, hint, base value, fine-tuned value, decimals, higher_is_better); ref=None drops the reference metrics."""
    rows = []
    if ref is not None:
        bleu = [sacrebleu.sentence_bleu(a, [ref]).score for a in answers]
        rl = [rouge.score(ref, a)["rougeL"].fmeasure for a in answers]
        rows += [("BLEU", "n-gram overlap with the reference, 0 to 100", *bleu, 1, True),
                 ("ROUGE-L F1", "longest shared word sequence, 0 to 1", *rl, 3, True)]
        scores = llm_judge([("base", question, ref, answers[0]), ("tuned", question, ref, answers[1])], JUDGE) if JUDGE != "off" else {}
        if len(scores) == 2:                                      # a failed or disabled judge leaves the row out
            rows.append(("Relevance", "how well the answer matches the reference, 1 to 5, graded by a language model",
                         scores["base"], scores["tuned"], 0, True))
    rows += [("Answer length", "words", len(answers[0].split()), len(answers[1].split()), 0, None)]
    return rows


E = html.escape                     # model text is escaped before it goes into the page


def md(text):
    """An answer as safe HTML: escaped first, then the little Markdown the models write (**bold**, *italic*, `code`,
    # headings) is turned into tags. Lists and line breaks stay as they are (the CSS keeps the line breaks)."""
    t = E(text)
    t = re.sub(r"^#{1,6}[ \t]+(.+)$", r"<strong>\1</strong>", t, flags=re.M)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<![\w*])\*(?![\s*])([^*\n]+?)(?<![\s*])\*(?![\w*])", r"<em>\1</em>", t)
    return re.sub(r"`([^`\n]+)`", r"<code>\1</code>", t)
SHELL = ("<div class='bar'><span class='wordmark'>OGMP methane QA</span>"
         "<span class='model'>Qwen2.5-1.5B-Instruct, base and QLoRA fine-tuned</span></div>")
EMPTY = ("<div class='state'><h2>No question yet</h2><p>Ask about methane emissions in oil and gas operations, or "
         "pick an example. Both models answer on their own, and their scores appear here.</p></div>")
SKELETON = "<div class='skeleton' aria-hidden='true'><span></span><span></span><span></span><span></span></div>"


def pane(title, who, answer, cls=""):
    """HTML for one answer panel; answer=None shows the loading placeholder."""
    if answer is None:
        body = f"<p class='waiting' role='status'>Writing the answer</p>{SKELETON}"
    else:
        n = len(answer.split())
        cut = ", <span class='cut-off'>cut off at the 1024-token limit</span>" if answer.endswith("\u2026") else ""
        body = f"<div class='answer'>{md(answer)}</div><p class='count'>{n} word{'s' * (n != 1)}{cut}</p>"
    return f"<article class='pane {cls}'><h2>{title}</h2><p class='who'>{who}</p>{body}</article>"


def page(basel=None, tuned=None, score=""):
    """Both answer panels side by side, then the scorecard HTML."""
    return ("<div class='panes'>"
            + pane("Base model", "Qwen2.5-1.5B-Instruct, adapter off", basel)
            + pane("Fine-tuned model", "Same weights with the OGMP LoRA adapter", tuned, "pane--tuned")
            + "</div>" + score)


def scorecard(question, basel, tuned):
    """Find the closest known question; with similarity >= MATCH score both answers against its reference,
    otherwise show the answer length only. Returns the scorecard HTML."""
    sims = (emb.encode([question], normalize_embeddings=True, convert_to_tensor=True) @ Q_EMB.T)[0]
    best = int(sims.argmax())
    sim = float(sims[best])
    if sim >= MATCH and same_subject(question, known_q[best]):
        p = known_pair[best]
        ref = (f"<div class='reference'><p class='matched'>Matched dataset question, similarity "
               f"<span class='sim'>{sim:.2f}</span>: {E(known_q[best])}</p>"
               f"<p class='ref'>{E(p['answer'])}</p>"
               f"<p class='src'>Reference answer from {E(p['doc'])}, section {E(p['section'])}</p></div>")
        rows = metrics(question, [basel, tuned], p["answer"])
        note = "" if any(r[0] == "Relevance" for r in rows) else ("<p class='note'>The relevance grader (a language model) is off or could not be reached, "
                                                                   "so relevance is not shown. Set NVIDIA_API_KEY or GEMINI_API_KEY in .env.</p>")
    else:
        ref = (f"<div class='reference reference--none'><p class='ref'>No reference answer in the dataset for this "
               f"question. The closest one, at similarity <span class='sim'>{sim:.2f}</span> (a match needs {MATCH}), is: "
               f"{E(known_q[best])}</p></div>")
        rows = metrics(question, [basel, tuned], None)
        note = "<p class='note'>BLEU, ROUGE-L and relevance need a reference answer, so only the answer length is shown.</p>"
    body = ""
    for name, hint, b, t, dec, higher in rows:
        better_b = higher is not None and round(b, dec) > round(t, dec)
        better_t = higher is not None and round(t, dec) > round(b, dec)
        cell = lambda v, win: f"<td class='{'better' if win else ''}'>{v:.{dec}f}</td>"
        body += (f"<tr><th scope='row'>{name}<span class='hint'>{hint}</span></th>"
                 f"{cell(b, better_b)}{cell(t, better_t)}</tr>")
    table = ("<table class='metrics'><caption class='visually-hidden'>Evaluation metrics for this question</caption>"
             "<thead><tr><th scope='col'>Metric</th><th scope='col'>Base</th><th scope='col'>Fine-tuned</th></tr></thead>"
             f"<tbody>{body}</tbody></table>")
    return f"<section class='score'><h2>Scorecard</h2>{ref}{table}{note}</section>"


def ask(question):
    """The button handler: yields the loading view, then the fine-tuned answer, then everything with scores."""
    question = (question or "").strip()
    if not question:
        yield EMPTY
        return
    try:
        yield page()
        tuned = generate(question, True)
        yield page(None, tuned)
        basel = generate(question, False)
        yield page(basel, tuned, scorecard(question, basel, tuned))
    except Exception as e:  # shown in the page, so a failed run never looks like an empty answer
        torch.cuda.empty_cache()
        yield (f"<div class='state state--error' role='alert'><h2>The answer could not be generated</h2>"
               f"<p>{E(type(e).__name__)}: {E(str(e)[:300])}</p><p>Close other programs using the GPU and ask again.</p></div>")


EXAMPLES = ["How much of the methane and VOCs carried by the TEG does a flash tank separator recover?",
            "What kinds of compressors can handle wet casinghead gas?",
            "Why is sending casinghead gas to a flare considered the last option?",
            "What is a heat exchanger?"]
# the page style: tokens, base rules and app rules joined into one stylesheet (Gradio takes CSS as a string)
UI = Path(__file__).resolve().parent / "ui"
CSS = "\n".join((UI / f).read_text() for f in ("tokens.css", "base.css", "app.css"))
CSS = "\n".join(l for l in CSS.splitlines() if not l.startswith("@import"))
FONTS = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Familjen+Grotesk:wght@500;600'
         '&family=IBM+Plex+Sans:wght@400;500&family=JetBrains+Mono:wght@400&display=swap">')

with gr.Blocks(title="OGMP methane QA: base vs fine-tuned") as demo:
    gr.HTML(SHELL)
    gr.HTML("<div class='ask-head'><h1>Ask the OGMP guidance</h1><p>Both models answer without seeing any document. "
            "When the question matches one in the checked dataset, its answer from the PDF is used to score them.</p></div>")
    with gr.Row(elem_classes=["ask-row"]):
        q = gr.Textbox(label="Question", placeholder="What share of methane does a glycol flash tank capture?",
                       elem_id="question", lines=1, max_lines=4, scale=5, autofocus=True)
        btn = gr.Button("Ask", elem_classes=["key", "key--primary"], scale=1, min_width=120)
    gr.HTML("<p class='tray-label'>Examples</p>")
    with gr.Row(elem_classes=["tray"]):
        ex = [gr.Button(t, elem_classes=["key"], size="sm") for t in EXAMPLES]
    out = gr.HTML(EMPTY, elem_classes=["result"])
    btn.click(ask, q, out, show_progress="hidden")
    q.submit(ask, q, out, show_progress="hidden")
    for b, t in zip(ex, EXAMPLES):
        b.click(lambda t=t: t, None, q).then(ask, q, out, show_progress="hidden")

if __name__ == "__main__":
    demo.queue().launch(share=args.share, css=CSS, head=FONTS, footer_links=[])
