"""Score a model's answers on the benchmark (the `test` split). Standard library only.

    python score.py data/test.jsonl predictions.jsonl [--variant clean]

`predictions.jsonl` holds one JSON line per (record, transcript variant): {"id": ..., "variant": "clean" | "messy",
"text": <the model's raw output>}. The output must be one JSON object, {"evidence": [line numbers], "answer": <one of the
question's option values>, "summary": "..."}; it is scored strictly (no repair of fences or truncation), and a pair with
no prediction is scored as empty. These are the scoring rules of the repository's `src/train/evaluate.py`.

Reports macro-F1 of the answer and F1 of the cited evidence lines on: all pairs, trained questions, held-out questions,
and held-out questions without a reworded twin among the trained ones (the number to read as zero-shot), each next to its
floor (every question's most common gold answer with no evidence, which needs no transcript).
"""

import argparse
import collections
import json
import re

INVALID = "<invalid>"


def parse(text):
    try:
        o = json.loads(text.strip())
    except json.JSONDecodeError:
        return None
    return o if isinstance(o, dict) else None



def score_pair(r, text):
    values = [o["value"] for o in r["question"]["options"]]
    n_lines = len(r["transcript"]["variants"][0]["lines"])
    gold_ev = set(r["label"]["evidence"])
    o = parse(text)
    ans = o.get("answer") if o else None
    pred = ans if isinstance(ans, str) and ans in values else INVALID  # a case-variant answer is not a correct one
    ev = o.get("evidence") if o else None
    ev_valid = (isinstance(ev, list) and all(isinstance(e, int) and not isinstance(e, bool) for e in ev)
                and all(1 <= e <= n_lines for e in ev) and ev == sorted(set(ev)))
    if not ev_valid:
        f1 = 0.0
    else:
        pev = set(ev)
        inter = len(pev & gold_ev)
        prec = (inter / len(pev)) if pev else (1.0 if not gold_ev else 0.0)
        rec = (inter / len(gold_ev)) if gold_ev else (1.0 if not pev else 0.0)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {"qid": r["question"]["id"], "gold": r["label"]["answer"], "pred": pred, "options": values, "ev_f1": f1,
            "held_out": r["held_out"], "twin": r["twin"]}


def macro_f1(rows, key="pred"):
    """Macro-F1 over every option of every question in the rows (plus any gold value); a class with neither gold nor
    predictions is left out of the mean."""
    classes = sorted({r["gold"] for r in rows} | {v for r in rows for v in r["options"]})
    f1s = []
    for c in classes:
        tp = sum(1 for r in rows if r["gold"] == c and r[key] == c)
        fp = sum(1 for r in rows if r["gold"] != c and r[key] == c)
        fn = sum(1 for r in rows if r["gold"] == c and r[key] != c)
        if 2 * tp + fp + fn:
            f1s.append(2 * tp / (2 * tp + fp + fn))
    return sum(f1s) / len(f1s) if f1s else 0.0


def majority(answers):
    counts = collections.Counter(answers)
    return min(counts, key=lambda a: (-counts[a], a))  # a tie goes to the alphabetically first


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("gold")
    p.add_argument("predictions")
    p.add_argument("--variant", default="clean", choices=["clean", "messy"])
    args = p.parse_args()
    gold = [json.loads(l) for l in open(args.gold)]
    gold = [r for r in gold if args.variant in {v["kind"] for v in r["transcript"]["variants"]}]
    ids = {r["id"] for r in gold}
    preds = {}
    for line in open(args.predictions):
        o = json.loads(line)
        if o["id"] in ids and o["variant"] == args.variant:
            preds.setdefault(o["id"], o["text"])  # the first prediction for a pair counts
    by_q = collections.defaultdict(list)
    for r in gold:
        by_q[r["question"]["id"]].append(r["label"]["answer"])
    floor_answer = {q: majority(a) for q, a in by_q.items()}
    rows, floor_rows = [], []
    for r in gold:
        rows.append(score_pair(r, preds.get(r["id"], "")))
        fr = score_pair(r, json.dumps({"evidence": [], "answer": floor_answer[r["question"]["id"]], "summary": ""}))
        floor_rows.append(fr)
    slices = {
        "all": lambda r: True,
        "trained questions": lambda r: not r["held_out"],
        "held-out questions": lambda r: r["held_out"],
        "held-out, no twin": lambda r: r["held_out"] and not r["twin"],
    }
    print(f"variant {args.variant}: {len(gold)} pairs, {sum(r['id'] in preds for r in gold)} with a prediction\n")
    print(f"{'slice':<20} {'pairs':>6} {'answer F1':>10} {'floor':>7} {'evidence F1':>12} {'floor':>7}")
    for name, keep in slices.items():
        sub = [x for x in rows if keep(x)]
        fsub = [x for x in floor_rows if keep(x)]
        print(f"{name:<20} {len(sub):>6} {macro_f1(sub):>10.3f} {macro_f1(fsub):>7.3f} "
              f"{sum(x['ev_f1'] for x in sub) / len(sub):>12.3f} {sum(x['ev_f1'] for x in fsub) / len(fsub):>7.3f}")


if __name__ == "__main__":
    main()
