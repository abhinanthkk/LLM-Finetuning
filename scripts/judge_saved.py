"""Blind 1-5 grading of the answers already saved in outputs_*/eval_answers_*.csv (no regeneration)."""
import csv, sys, json, os
from pathlib import Path
from dotenv import load_dotenv
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
load_dotenv(ROOT / ".env")
import eval as ev
model = sys.argv[1]
OUTD = os.environ.get("OUTD", "outputs_v7")
JT = os.environ.get("JTAG", "")
for tag in sys.argv[2:] or ("seen", "unseen"):
    rows = list(csv.DictReader(open(ROOT / f"{OUTD}/eval_answers_{tag}.csv", encoding="utf-8")))
    items = [(f"{n}:{r['id']}", r["question"], r["reference"], r[f"{n}_answer"]) for r in rows for n in ("base", "finetuned")]
    sc = ev.judge(items, model, batch=90)
    json.dump(sc, open(ROOT / f"{OUTD}/judge{JT}_{tag}.json", "w"))
    for n in ("base", "finetuned"):
        v = [sc[f"{n}:{r['id']}"] for r in rows if f"{n}:{r['id']}" in sc]
        print(tag, n, f"mean {sum(v)/len(v):.2f}", f"n={len(v)}", "correct(>=4):", sum(x >= 4 for x in v), "wrong(<=2):", sum(x <= 2 for x in v))
