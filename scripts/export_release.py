"""Build the public Hugging Face release of labelled data v1: the general questions on the permissively licensed corpora.

    uv run python -m scripts.export_release [--out data/labelled_data/release-hf]

The cut is Track P (AppTek, Taskmaster, ACI-Bench; no SPoRC) and the `general_qa` family only, from the frozen splits
(`train.jsonl`, `val.jsonl`, `benchmark.jsonl`). Every record in it was labelled by one local open-weight model (Apache-2.0),
and the script refuses to write if any record says otherwise. Fields that belong to this machine or to other labellers are
dropped: billing and timestamps, `verification`, `ablation`, `provenance` and the second-labeller `opus_label`.
Each benchmark record gets `held_out` (the question never appears in training) and `twin` (a held-out question with a
reworded twin among the trained ones), so the scorer can reproduce the repository's headline slices.

Writes `data/{train,validation,test}.jsonl`, `questions.jsonl` (the questions used, with their options and grading
rules) and `NOTICE.md`; the dataset card and `score.py` are added from `release/`.
"""

import argparse
import json
import shutil
from pathlib import Path

from src.train.evaluate import TWINNED_HELD_OUT

SRC = Path("data/labelled_data")
SPLITS = {"train": "train", "val": "validation", "benchmark": "test"}
LABELLER = "ollama:qwen3.8"
KEEP_META = ("domain", "duration_s", "locale", "subset", "split_file")


def release_record(r: dict, split: str) -> dict:
    out = {
        "id": r["id"],
        "dataset": r["dataset"],
        "source_id": r["source_id"],
        "question": r["question"],
        "transcript": r["transcript"],
        "label": r["label"],
        "labeller": r["generation_info"]["name"],
        "labelled_variant": r["generation_info"].get("labelled_variant"),
        # every split carries the same columns (the datasets library refuses splits whose schemas differ)
        "meta": {k: (r.get("meta") or {}).get(k) for k in KEEP_META},
        "held_out": split == "benchmark" and r["cell"] == "unseen_q",
    }
    out["twin"] = out["held_out"] and r["question"]["id"] in TWINNED_HELD_OUT
    return out


def check(r: dict) -> None:
    assert r["track"] == "track-p" and r["question"]["family"] == "general_qa", r["id"]
    assert r["dataset"] in ("apptek", "taskmaster", "aci_bench"), r["id"]
    assert r["generation_info"]["name"] == LABELLER, (r["id"], r["generation_info"]["name"])
    assert not r.get("verification") and not r.get("ablation"), r["id"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(SRC / "release-hf"))
    args = p.parse_args()
    out = Path(args.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    questions: dict[str, dict] = {}
    counts = {}
    for split, name in SPLITS.items():
        n = 0
        with (out / "data" / f"{name}.jsonl").open("w") as f:
            for line in (SRC / f"{split}.jsonl").open():
                r = json.loads(line)
                if r["track"] != "track-p" or r["question"]["family"] != "general_qa":
                    continue
                check(r)
                rec = release_record(r, split)
                q = dict(rec["question"])
                if split == "benchmark":
                    q["held_out"], q["twin"] = rec["held_out"], rec["twin"]
                questions.setdefault(q["id"], q)
                if split == "benchmark":  # the benchmark's held-out status wins over a train-side copy
                    questions[q["id"]].update(held_out=rec["held_out"], twin=rec["twin"])
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
        counts[name] = n
    with (out / "questions.jsonl").open("w") as f:
        for q in sorted(questions.values(), key=lambda q: q["id"]):
            q.setdefault("held_out", False)
            q.setdefault("twin", False)
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    for extra in ("README.md", "NOTICE.md", "score.py"):
        src = Path("release/dataset") / extra
        if src.exists():
            shutil.copy(src, out / extra)
    held = sum(q["held_out"] for q in questions.values())
    twins = sum(q["twin"] for q in questions.values())
    print(f"release -> {out}: " + ", ".join(f"{k} {v}" for k, v in counts.items())
          + f"; questions {len(questions)} ({held} held out, {twins} of them twinned)")


if __name__ == "__main__":
    main()
