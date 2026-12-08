"""Per-kind scores and error categories for the fine-tuned model -> $OUTD/error_analysis.md."""
import csv, json, re, collections
import numpy as np
from pathlib import Path
import os
R = Path(__file__).resolve().parent.parent
OUTD, DATA = os.environ.get("OUTD", "outputs_v7"), os.environ.get("DATA", "data/qa/long")
kind = {}
for s in ("test_seen", "test_unseen"):
    for l in open(R / f"{DATA}/{s}.jsonl", encoding="utf-8"):
        r = json.loads(l); kind[r["id"]] = r["kind"]
nums = lambda s: set(re.findall(r"\d+(?:\.\d+)?", s))
md = ["# Error analysis (fine-tuned model; judge = gemini-3.5-flash-lite, 1-5)\n"]
for t in ("seen", "unseen"):
    rows = list(csv.DictReader(open(R / f"{OUTD}/eval_answers_{t}.csv", encoding="utf-8")))
    j = json.load(open(R / f"{OUTD}/judge_{t}.json"))
    md += [f"## test_{t} (n = {len(rows)})\n", "| kind | n | ROUGE-L base | ROUGE-L ft | judge base | judge ft | ft judged >=4 |", "|---|---|---|---|---|---|---|"]
    g = collections.defaultdict(list)
    for r in rows: g[kind[r["id"]]].append(r)
    for k, v in sorted(g.items()):
        m = lambda c: np.mean([float(x[c]) for x in v])
        jb = np.mean([j[f"base:{x['id']}"] for x in v]); jf = [j[f"finetuned:{x['id']}"] for x in v]
        md.append(f"| {k} | {len(v)} | {m('base_rougeL'):.3f} | {m('ft_rougeL'):.3f} | {jb:.2f} | {np.mean(jf):.2f} | {sum(x >= 4 for x in jf)} |")
    cat = collections.Counter()
    for r in rows:
        s = j[f"finetuned:{r['id']}"]
        a, ref = r["finetuned_answer"], r["reference"]
        if s >= 4: cat["correct (4-5)"] += 1
        elif s == 3: cat["partly correct (3)"] += 1
        elif nums(a) and not nums(a) <= nums(ref) | nums(r["question"]): cat["wrong (1-2): number not in the reference"] += 1
        else: cat["wrong (1-2): other invented or off-topic content"] += 1
    md += ["", "| outcome | answers |", "|---|---|"] + [f"| {k} | {v} |" for k, v in cat.most_common()] + [""]
    worst = [r for r in rows if j[f"finetuned:{r['id']}"] <= 1][:4]
    md.append("Examples judged 1:\n")
    for r in worst: md.append(f"- Q: {r['question']}\n  - reference: {r['reference'][:160]}\n  - fine-tuned: {r['finetuned_answer'][:160]}")
    md.append("")
(R / OUTD / "error_analysis.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
