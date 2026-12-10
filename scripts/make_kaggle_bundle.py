"""Packs what a Kaggle (or Colab) GPU run needs into one zip: the scripts, the QA splits and the runbook. Never the
.env key, adapters, figures or caches. Usage: make_kaggle_bundle.py OUT.zip   (upload it as a private Kaggle dataset)"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEEP = ["scripts/train.py", "scripts/eval.py", "scripts/split_qa.py", "scripts/make_qa.py", "scripts/rejudge.py",
        "kaggle/README.md", "kaggle/requirements.txt", "kaggle/run.sh"]
KEEP += [f"data/qa/{p}.jsonl" for p in ("train", "val", "test_seen", "test_unseen", "test_new")]
KEEP += [f"data/qa/long/{p}.jsonl" for p in ("train", "val", "test_seen", "test_unseen", "test_new")]


def main():
    out = Path(sys.argv[1])
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in KEEP:
            f = ROOT / rel
            if f.exists():
                z.write(f, rel)
            else:
                print(f"missing, skipped: {rel}")
    print(f"{out}: {out.stat().st_size / 2**20:.1f} MiB, {len(zipfile.ZipFile(out).namelist())} files")


if __name__ == "__main__":
    main()
