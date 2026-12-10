"""Answers the test questions with the base and the fine-tuned model and scores both (BLEU, ROUGE-L, relevance,
confidence intervals); writes the answers CSV, the results JSON and a Markdown report."""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs_final"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EMBED = "BAAI/bge-small-en-v1.5"


@torch.no_grad()
def generate(model, tok, prompts, batch=8, max_new=1024, rep_penalty=1.0):
    """Greedy answers for a list of chat prompts, 8 at a time."""
    tok.padding_side = "left"                                  # decoder-only models generate from the right edge
    out = []
    for k in range(0, len(prompts), batch):
        enc = tok.apply_chat_template(prompts[k:k + batch], add_generation_prompt=True, return_tensors="pt",
                                      padding=True, return_dict=True).to("cuda")
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, top_k=None,
                             repetition_penalty=rep_penalty, pad_token_id=tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        done = (new == tok.eos_token_id).any(1) | (new == tok.convert_tokens_to_ids("<|im_end|>")).any(1)
        generate.unfinished += int((~done).sum())                  # answers that hit max_new without ending
        out += [tok.decode(g, skip_special_tokens=True).strip() for g in new]
        print(f"  {min(k + batch, len(prompts))}/{len(prompts)}", flush=True)
    print(f"  unfinished answers (hit the {max_new}-token limit): {generate.unfinished} of {len(prompts)}")
    return out


generate.unfinished = 0


def bootstrap_diff(a, b, n=2000, seed=0):
    """95% CI of mean(b - a) over questions, resampling questions with replacement."""
    rng = np.random.default_rng(seed)
    d = np.asarray(b) - np.asarray(a)
    means = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


JUDGE_PROMPT = """You are grading answers from a question-answering assistant about methane emissions in oil and gas
(OGMP technical guidance). For each item, compare the ANSWER with the REFERENCE answer and score correctness:
5 = fully correct and complete; 4 = correct with a minor omission; 3 = partly correct;
2 = mostly wrong, vague or off-topic; 1 = wrong or contains invented facts or numbers.
Judge facts, not wording or length. Return only a JSON object mapping each item id to its score, e.g. {{"7": 4}}.

{items}"""


def judge(items, model, batch=40):
    """items: list of (key, question, reference, answer). Returns {key: score}. Shuffled so the grader cannot tell
    which model wrote an answer."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_qa
    items = items[:]
    random.Random(1).shuffle(items)
    scores = {}
    for k in range(0, len(items), batch):
        group = items[k:k + batch]
        text = "\n\n".join(f"ITEM {i}\nQUESTION: {q}\nREFERENCE: {r}\nANSWER: {a}" for i, (_, q, r, a) in enumerate(group))
        try:
            raw = make_qa.ask(model, JUDGE_PROMPT.format(items=text))        # model "nim:<id>" = NVIDIA, else Gemini
            got = json.loads(raw[raw.find("{"):raw.rfind("}") + 1])
            got = {str(k).removeprefix("ITEM ").strip(): v for k, v in got.items()}      # the model sometimes echoes the "ITEM " label
        except Exception as e:                                  # quota, network or a malformed reply: keep what is judged so far
            print(f"  judging stopped after {len(scores)} answers ({type(e).__name__}); answers are saved, rejudge the rest later")
            break
        for i, (key_, *_rest) in enumerate(group):
            s = got.get(str(i))
            if isinstance(s, (int, float)) and 1 <= s <= 5:
                scores[key_] = float(s)
        print(f"  judged {min(k + batch, len(items))}/{len(items)}", flush=True)
    return scores


def main():
    """Answer the test set with both models, score every answer, write the CSV, JSON results and Markdown report."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", help="LLM model id for blind 1-5 grading (optional)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--adapter", default="outputs_final/adapter")
    ap.add_argument("--test", default="data/qa/test_seen.jsonl")
    ap.add_argument("--out", default="outputs_final")
    ap.add_argument("--tag", default="", help="suffix for output file names, e.g. _seen")
    ap.add_argument("--skip-base", action="store_true", help="do not generate or score the base model's answers (halves the run time)")
    ap.add_argument("--rep-penalty", type=float, default=1.0, help="repetition penalty at generation (1 = off)")
    ap.add_argument("--max-new", type=int, default=1024, help="answer length limit in tokens")
    ap.add_argument("--fp16", action="store_true", help="fp16 instead of bf16, for GPUs without bf16 (T4, P100)")
    args = ap.parse_args()

    global OUT
    OUT = ROOT / args.out
    OUT.mkdir(exist_ok=True)
    test = [json.loads(l) for l in open(ROOT / args.test, encoding="utf-8")][:args.limit]
    prompts = [r["prompt"] for r in test]
    refs = [r["completion"][0]["content"] for r in test]

    tok = AutoTokenizer.from_pretrained(MODEL)
    dt = torch.float16 if args.fp16 else torch.bfloat16
    base = AutoModelForCausalLM.from_pretrained(MODEL, device_map={"": 0}, dtype=dt,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dt))
    model = PeftModel.from_pretrained(base, str(ROOT / args.adapter)).eval()
    print("generating: fine-tuned")
    tuned = generate(model, tok, prompts, max_new=args.max_new, rep_penalty=args.rep_penalty)
    basel = None
    if not args.skip_base:
        print("generating: base (adapter disabled)")
        with model.disable_adapter():                          # same weights, adapter off = the base model
            basel = generate(model, tok, prompts, max_new=args.max_new, rep_penalty=args.rep_penalty)
    del model, base
    torch.cuda.empty_cache()

    import sacrebleu
    from rouge_score import rouge_scorer
    from sentence_transformers import SentenceTransformer
    rs = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    emb = SentenceTransformer(EMBED, device="cuda")
    E_ref = emb.encode(refs, normalize_embeddings=True)

    per, results = {}, {}
    systems = [("finetuned", tuned)] if args.skip_base else [("base", basel), ("finetuned", tuned)]
    for name, ans in systems:
        E = emb.encode(ans, normalize_embeddings=True)
        per[name] = {
            "bleu": [sacrebleu.sentence_bleu(a, [r]).score for a, r in zip(ans, refs)],
            "rougeL": [rs.score(r, a)["rougeL"].fmeasure for a, r in zip(ans, refs)],
            "relevance": [float(x) for x in (E * E_ref).sum(1)],
            "words": [len(a.split()) for a in ans],
        }
        results[name] = {"BLEU (corpus)": sacrebleu.corpus_bleu(ans, [refs]).score,
                         **{k: float(np.mean(v)) for k, v in per[name].items() if k != "bleu"}}

    if args.judge:
        print(f"judging with {args.judge}")
        items = [(f"{n}:{i}", test[i]["prompt"][-1]["content"], refs[i], ans[i])
                 for n, ans in systems for i in range(len(test))]
        sc = judge(items, args.judge)
        for n, _ in systems:
            per[n]["judge"] = [sc.get(f"{n}:{i}", float("nan")) for i in range(len(test))]
            results[n]["judge (1-5)"] = float(np.nanmean(per[n]["judge"]))

    diffs = {} if args.skip_base else {m: bootstrap_diff(per["base"][m], per["finetuned"][m]) for m in per["base"]
             if m != "words" and not np.isnan(per["base"][m]).any() and not np.isnan(per["finetuned"][m]).any()}
    results["difference (finetuned - base), mean and 95% CI"] = diffs
    results["n_test"] = len(test)
    json.dump(results, open(OUT / f"eval_results{args.tag}.json", "w"), indent=2)

    with open(OUT / f"eval_answers{args.tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        cols = [m for m in per["finetuned"]]
        w.writerow(["id", "doc", "type", "source", "question", "reference", "base_answer", "finetuned_answer"]
                   + [f"base_{m}" for m in cols] + [f"ft_{m}" for m in cols])
        for i, r in enumerate(test):
            w.writerow([r["id"], r["doc"], r["type"], r["source"], r["prompt"][-1]["content"], refs[i], basel[i] if basel else "", tuned[i]]
                       + [round(per["base"][m][i], 4) if basel else "" for m in cols] + [round(per["finetuned"][m][i], 4) for m in cols])

    rows = [("BLEU (sacreBLEU corpus, 0-100)", "BLEU (corpus)", "bleu"), ("ROUGE-L F1", "rougeL", "rougeL"),
            ("Relevance (embedding cosine)", "relevance", "relevance"), ("LLM judge (1-5)", "judge (1-5)", "judge"),
            ("Answer length (words)", "words", None)]
    md = [f"# Base vs fine-tuned: Qwen2.5-1.5B-Instruct on OGMP QA ({args.test}, n = {len(test)})\n",
          "| Metric | Base | Fine-tuned | Change (95% CI) |", "|---|---|---|---|"]
    for label, key, dkey in rows:
        if key not in results["finetuned"]:
            continue
        ci = ""
        if dkey in diffs:
            m, lo, hi = diffs[dkey]
            ci = f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]" if dkey != "bleu" else f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}] (sentence-level)"
        md.append(f"| {label} | {results['base'][key]:.3f} | " if not args.skip_base else f"| {label} | - | ")
        md[-1] += f"{results['finetuned'][key]:.3f} | {ci} |"
    (OUT / f"eval_report{args.tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
