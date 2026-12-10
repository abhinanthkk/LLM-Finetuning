"""Judges saved answers (an eval_answers CSV) against the references of another test file, without generating again.
Used to compare models trained on different answer styles against the same reference.
Usage: rejudge.py ANSWERS.csv REFS.jsonl JUDGE_MODEL OUT.json [OUT.csv]
OUT.json: {question id: score}; OUT.csv: the judged rows with an ft_judge column, for summarize_runs.py."""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import eval as ev


def main():
    answers, refs, model, out = sys.argv[1:5]
    ref = {r["id"]: r["completion"][0]["content"] for r in map(json.loads, open(refs, encoding="utf-8"))}
    rows = [r for r in csv.DictReader(open(answers, encoding="utf-8")) if r["id"] in ref]
    scores = ev.judge([(r["id"], r["question"], ref[r["id"]], r["finetuned_answer"]) for r in rows], model)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(scores), encoding="utf-8")
    if len(sys.argv) > 5:
        Path(sys.argv[5]).parent.mkdir(parents=True, exist_ok=True)
        with open(sys.argv[5], "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) + ["ft_judge"])
            w.writeheader()
            w.writerows({**r, "ft_judge": scores.get(r["id"], "nan")} for r in rows)
    vals = list(scores.values())
    print(f"{len(vals)} judged; >=4: {sum(v >= 4 for v in vals) / len(vals):.1%}; mean {sum(vals) / len(vals):.2f}")


if __name__ == "__main__":
    main()
