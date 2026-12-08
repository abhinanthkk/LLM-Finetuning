"""Re-scores saved answers of any run on the same footing: fact match against the SHORT reference answer (numbers and
key terms, no judge, independent of answer length), the LLM judge if available, and the consistency of answers across
rewordings of one question; confidence intervals resample distinct questions, not rows.
Usage: rescore.py OUTDIR DATADIR   e.g. rescore.py outputs_v7 data/qa/long"""
import csv, json, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
out, data = ROOT / sys.argv[1], ROOT / sys.argv[2]
raw = {p["id"]: p for p in map(json.loads, open(ROOT / "data/qa/qa_raw.jsonl", encoding="utf-8"))}
STOP = set("the and for that this with from are was were has have had not but can may will which when where what their there these those been being into than then also such each other more most some any all only over under between during about after before".split())
stem = lambda w: re.sub(r"(ies|es|s|ing|ed|ly)$", "", w)
nums = lambda s: set(re.findall(r"\d+(?:\.\d+)?", s.replace(",", "")))
terms = lambda s: {stem(w) for w in re.findall(r"[a-z][a-z-]{4,}", s.lower())} - {stem(w) for w in STOP}


def recall(ref_set, ans_set):
    return len(ref_set & ans_set) / len(ref_set) if ref_set else float("nan")


def cluster_ci(a, b, groups, n=2000, seed=0):
    """Mean of (b - a) with a 95% interval from resampling groups (distinct questions) with replacement."""
    d = np.asarray(b, float) - np.asarray(a, float); ok = ~np.isnan(d)
    ids = sorted(set(g for g, k in zip(groups, ok) if k)); by = {g: [] for g in ids}
    for g, x, k in zip(groups, d, ok):
        if k: by[g].append(x)
    rng = np.random.default_rng(seed); means = []
    for _ in range(n):
        pick = rng.integers(0, len(ids), len(ids))
        vals = [x for i in pick for x in by[ids[i]]]
        means.append(np.mean(vals))
    return float(np.nanmean(d)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda")
    lines = [f"# Re-scored on the same footing: {out.name}\n"]
    for tag in ("seen", "unseen", "new"):
        rows = list(csv.DictReader(open(out / f"eval_answers_{tag}.csv", encoding="utf-8")))
        base_of = {r["id"]: r["base_id"] for r in map(json.loads, open(data / f"test_{tag}.jsonl", encoding="utf-8"))}
        g = [base_of[r["id"]] for r in rows]
        short = [raw[b]["answer"] for b in g]
        m = {}
        for who in ("base", "finetuned"):
            ans = [r[f"{who}_answer"] for r in rows]
            m[who] = {"number recall": [recall(nums(s), nums(a)) for s, a in zip(short, ans)],
                      "term recall": [recall(terms(s), terms(a)) for s, a in zip(short, ans)],
                      "ROUGE-L (own ref.)": [float(r[("base_" if who == "base" else "ft_") + "rougeL"]) for r in rows],
                      "relevance": [float(r[("base_" if who == "base" else "ft_") + "relevance"]) for r in rows]}
            jf = out / f"judge_{tag}.json"
            if jf.exists():
                j = json.load(open(jf)); m[who]["judge (1-5)"] = [j.get(f"{who}:{r['id']}", float("nan")) for r in rows]
        lines += [f"## test_{tag} ({len(rows)} rows, {len(set(g))} distinct questions)\n", "| metric | base | fine-tuned | change [95% CI, by question] |", "|---|---|---|---|"]
        for k in m["base"]:
            d, lo, hi = cluster_ci(m["base"][k], m["finetuned"][k], g)
            lines.append(f"| {k} | {np.nanmean(m['base'][k]):.3f} | {np.nanmean(m['finetuned'][k]):.3f} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
        # consistency: mean cosine between the fine-tuned answers to rewordings of the same question
        E = emb.encode([r["finetuned_answer"] for r in rows], normalize_embeddings=True)
        cons = []
        for b in set(g):
            ix = [i for i, x in enumerate(g) if x == b]
            if len(ix) > 1:
                S = E[ix] @ E[ix].T; cons.append(S[np.triu_indices(len(ix), 1)].mean())
        lines += [f"\nConsistency (answers to rewordings of one question, cosine): {np.mean(cons):.3f} over {len(cons)} questions with rewordings\n"]
    (out / "rescore.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
