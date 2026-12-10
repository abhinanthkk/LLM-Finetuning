"""Create an automatic, reference-based error analysis from eval.py answer CSVs.

For each test split, summarizes automatic metrics by QA kind, checks recall of numbers
from the short reference answers, and prints low-overlap examples for manual review.
Run eval.py for the seen, unseen, and new splits first.
"""
import csv
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTD = ROOT / os.environ.get("OUTD", "outputs_final")
DATA = ROOT / os.environ.get("DATA", "data/qa/long")
SPLITS = ("seen", "unseen", "new")
METRICS = (("Mean sentence BLEU", "ft_bleu", "base_bleu"),
           ("ROUGE-L", "ft_rougeL", "base_rougeL"),
           ("Relevance", "ft_relevance", "base_relevance"))
NUM = re.compile(r"\d+(?:\.\d+)?")


def numbers(text):
    """Normalized numeric values in text; punctuation and thousands separators are ignored."""
    return set(NUM.findall((text or "").replace(",", "")))


def mean(values):
    vals = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    return sum(vals) / len(vals) if vals else float("nan")


def fmt(value):
    return f"{value:.3f}" if value is not None and math.isfinite(value) else "—"


def load_split(split, short_answers):
    """Join saved generation metrics with split metadata and canonical short references."""
    answers_path = OUTD / f"eval_answers_{split}.csv"
    split_path = DATA / f"test_{split}.jsonl"
    if not answers_path.exists() or not split_path.exists():
        raise SystemExit(
            f"Missing {answers_path.name} or {split_path}. Run scripts/eval.py for the {split} split first."
        )
    metadata = {r["id"]: r for r in map(json.loads, split_path.open(encoding="utf-8"))}
    rows = list(csv.DictReader(answers_path.open(encoding="utf-8", newline="")))
    for row in rows:
        m = metadata.get(row["id"])
        if m is None:
            raise SystemExit(f"Question {row['id']} in {answers_path.name} is absent from {split_path}.")
        base_id = m.get("base_id", row["id"])
        row["_kind"] = m.get("kind", "unknown")
        row["_base_id"] = base_id
        row["_num_ref"] = numbers(short_answers.get(base_id, {}).get("answer", ""))
        row["_num_answer"] = numbers(row.get("finetuned_answer", ""))
    return rows


def number_recall(row):
    """Recall of distinct numbers in the canonical short answer; NA if reference has no number."""
    reference = row["_num_ref"]
    if not reference:
        return None
    return len(reference & row["_num_answer"]) / len(reference)


def metric_value(row, column):
    try:
        return float(row[column])
    except (KeyError, TypeError, ValueError):
        return None


def main():
    raw_path = ROOT / "data/qa/qa_raw.jsonl"
    short_answers = {p["id"]: p for p in map(json.loads, raw_path.open(encoding="utf-8"))}
    all_rows = {}
    for split in SPLITS:
        all_rows[split] = load_split(split, short_answers)

    report = [
        "# Automated error analysis — OGMP QA",
        "",
        "This report uses reference-based automatic metrics only. It does not assign a correctness label. Low text overlap,"
        " low semantic similarity, or a missed reference number is a signal for manual review, not proof that an answer is wrong.",
        "",
        "## Split-level overview",
        "",
        "| Split | Rows | Base questions | Mean sentence BLEU | ROUGE-L | Relevance | Number recall (numeric references) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split, rows in all_rows.items():
        nums = [number_recall(r) for r in rows]
        ref_num_count = sum(bool(r["_num_ref"]) for r in rows)
        report.append(
            f"| {split} | {len(rows)} | {len({r['_base_id'] for r in rows})} | "
            f"{fmt(mean(metric_value(r, 'ft_bleu') for r in rows))} | "
            f"{fmt(mean(metric_value(r, 'ft_rougeL') for r in rows))} | "
            f"{fmt(mean(metric_value(r, 'ft_relevance') for r in rows))} | "
            f"{fmt(mean(nums))} ({ref_num_count} rows) |"
        )

    report += ["", "## Results by QA kind", "",
               "The table compares the base output with the fine-tuned output. Kind labels are text, table, diagram, photo, and equation.", "",
               "| Split | Kind | Rows | Base ROUGE-L | Fine-tuned ROUGE-L | Base relevance | Fine-tuned relevance | Fine-tuned number recall* |",
               "|---|---|---:|---:|---:|---:|---:|---:|"]
    for split, rows in all_rows.items():
        grouped = defaultdict(list)
        for row in rows:
            grouped[row["_kind"]].append(row)
        for kind, group in sorted(grouped.items()):
            report.append(
                f"| {split} | {kind} | {len(group)} | "
                f"{fmt(mean(metric_value(r, 'base_rougeL') for r in group))} | "
                f"{fmt(mean(metric_value(r, 'ft_rougeL') for r in group))} | "
                f"{fmt(mean(metric_value(r, 'base_relevance') for r in group))} | "
                f"{fmt(mean(metric_value(r, 'ft_relevance') for r in group))} | "
                f"{fmt(mean(number_recall(r) for r in group))} |"
            )
    report += ["", "*Number recall is calculated only for rows whose canonical short answer contains at least one number. "
               "It checks whether those reference numbers appear in the fine-tuned answer; units and technical meaning are not validated.", ""]

    report += ["## Metric changes by split", "",
               "| Split | Metric | Base | Fine-tuned | Change (fine-tuned − base) |",
               "|---|---|---:|---:|---:|"]
    for split, rows in all_rows.items():
        for label, tuned_col, base_col in METRICS:
            base_score = mean(metric_value(r, base_col) for r in rows)
            tuned_score = mean(metric_value(r, tuned_col) for r in rows)
            change = tuned_score - base_score if math.isfinite(base_score) and math.isfinite(tuned_score) else float("nan")
            report.append(f"| {split} | {label} | {fmt(base_score)} | {fmt(tuned_score)} | {change:+.3f} |" if math.isfinite(change)
                          else f"| {split} | {label} | {fmt(base_score)} | {fmt(tuned_score)} | — |")

    report += ["", "## Examples for manual review", "",
               "These are the three lowest-ROUGE-L fine-tuned answers in each split. Low overlap can also occur for a valid paraphrase;"
               " compare the full source and answer before classifying a failure.", ""]
    for split, rows in all_rows.items():
        report += [f"### {split}", ""]
        for row in sorted(rows, key=lambda x: metric_value(x, "ft_rougeL") or 0)[:3]:
            question = row["question"].replace("\n", " ")
            reference = row["reference"].replace("\n", " ")
            answer = row["finetuned_answer"].replace("\n", " ")
            report += [f"- **Question:** {question}",
                       f"  - **ROUGE-L / relevance / number recall:** {fmt(metric_value(row, 'ft_rougeL'))} / "
                       f"{fmt(metric_value(row, 'ft_relevance'))} / {fmt(number_recall(row))}",
                       f"  - **Reference:** {reference[:350]}",
                       f"  - **Fine-tuned answer:** {answer[:350]}"]
        report.append("")

    out_path = OUTD / "error_analysis.md"
    out_path.write_text("\n".join(report).rstrip() + "\n", encoding="utf-8")
    print(f"Wrote {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
