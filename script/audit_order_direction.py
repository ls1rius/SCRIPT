"""Describe same-pair outcome transitions after RGB reversal; original labels stay fixed."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_online_pilot import read, write


def outcome(pred, gold):
    if len(set(gold)) != 2:
        raise ValueError("need two different labels")
    if pred == gold:
        return "correct"
    if pred == gold[::-1]:
        return "inverted"
    return "same" if pred[0] == pred[1] else "other"


def change(before, after):
    a = 1 if before > 0.001 else -1 if before < -0.001 else 0
    b = 1 if after > 0.001 else -1 if after < -0.001 else 0
    return f"{a:+d} to {b:+d}"


def audit(root, forward, reverse):
    if not read(root / "report.json")["complete"]:
        raise ValueError("incomplete")
    ids = read(root / "pilot.json")
    pairs = {
        r["pair_id"]: r
        for r in map(json.loads, (root / "meta/data.jsonl").read_text().splitlines())
    }
    cases = read(root / "cases.json")
    rows = []
    for uid in ids:
        meta = pairs[uid]
        a, b = ["ABCDEF".index(meta["answer_" + k]) for k in "ab"]
        data = []
        for branch in "AB":
            key = uid + "_" + branch
            c = cases[key]
            assert c["arms"][forward] == c["arms"][reverse][::-1]
            assert c["clock"].get(forward, c["arms"][forward]) == c["clock"][reverse]
            data.append(read(root / "shards/s0" / f"{key}.json"))
        statuses = []
        d = []
        for arm in [forward, reverse]:
            x, y = [v[arm]["raw"] for v in data]
            p = tuple(max(range(len(z)), key=z.__getitem__) for z in (x, y))
            statuses.append(outcome(p, (a, b)))
            d.append(x[a] - x[b] - y[a] + y[b])
        rows.append(
            {
                "pair": uid,
                "task": meta["task"],
                "before": statuses[0],
                "after": statuses[1],
                "signed_differences": d,
                "direction": change(*d),
            }
        )

    def table(data):
        return {
            "n": len(data),
            "predictions": dict(
                Counter(r["before"] + " to " + r["after"] for r in data)
            ),
            "directions": dict(Counter(r["direction"] for r in data)),
        }

    return {
        "forward": forward,
        "reverse": reverse,
        "all": table(rows),
        "by_task": {
            task: table([r for r in rows if r["task"] == task])
            for task in sorted({r["task"] for r in rows})
        },
        "rows": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    a = p.parse_args()
    arms = read(a.root / "protocol.json")["arms"]
    report = {}
    for forward, reverse in [("spread16", "reverse"), ("first8", "first8_rev")]:
        if reverse not in arms:
            continue
        result = audit(a.root, forward, reverse)
        report[forward] = result
        print(forward, result["all"])
    write(a.root / "direction.json", report)
