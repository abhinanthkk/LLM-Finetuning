"""One table across runs: share of fine-tuned answers judged correct (score >= 4) and low (<= 2), mean judge score,
ROUGE-L and relevance, per test split. Reads outputs_<run>/eval_answers_<split>.csv written by eval.py --judge.
Usage: summarize_runs.py RUN [RUN ...]   e.g. summarize_runs.py outputs_v11 outputs_v12a"""
import csv
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ("seen", "unseen", "new")


def load(run, split):
    f = ROOT / run / f"eval_answers_{split}.csv"
    return list(csv.DictReader(open(f, encoding="utf-8"))) if f.exists() else []


def main():
    print(f"| run | split | n | judged >=4 | judged <=2 | mean judge | ROUGE-L | relevance |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for run in sys.argv[1:]:
        allj = []
        for split in SPLITS:
            rows = load(run, split)
            j = [float(r["ft_judge"]) for r in rows if r.get("ft_judge") not in (None, "", "nan")]
            if not rows:
                continue
            allj += j
            f = lambda k: st.mean(float(r[k]) for r in rows)
            print(f"| {run} | {split} | {len(rows)} | {sum(x >= 4 for x in j) / max(1, len(j)):.1%} | "
                  f"{sum(x <= 2 for x in j) / max(1, len(j)):.1%} | {st.mean(j) if j else float('nan'):.2f} | "
                  f"{f('ft_rougeL'):.3f} | {f('ft_relevance'):.3f} |")
        if allj:
            print(f"| {run} | **all** | {len(allj)} | {sum(x >= 4 for x in allj) / len(allj):.1%} | "
                  f"{sum(x <= 2 for x in allj) / len(allj):.1%} | {st.mean(allj):.2f} | | |")


if __name__ == "__main__":
    main()
