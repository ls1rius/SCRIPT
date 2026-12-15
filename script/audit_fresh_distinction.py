"""Separate task mix, duration and identical input from new-pair order sensitivity."""

import argparse
import functools
import operator
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from script.run_online_pilot import read, write
from script.run_order_extension import verify


def records(d, meta):
    ids = read(d / "pilot.json")
    cases = read(d / "cases.json")
    report = read(d / "report.json")
    assert report["complete"]
    if "rows" in report:
        predictions = {
            r["id"] + "_" + b: r["pred"][b] for r in report["rows"] for b in "AB"
        }
    else:
        predictions = read(d / "predictions.json")
    rows = []
    for i in ids:
        q = meta[i]
        a, b = [i + "_" + s for s in "AB"]
        x, y = [
            np.load(d / "frames" / f"{u}.npy", allow_pickle=False, mmap_mode="r")
            for u in [a, b]
        ]
        idx, jdx = [cases[u]["arms"]["plain"] for u in [a, b]]
        diff = int(sum(not np.array_equal(x[j], y[k]) for j, k in zip(idx, jdx)))
        p, r = [
            tuple(predictions[u][k] for u in [a, b])
            for k in ["plain", "plain_middle_rev"]
        ]
        if diff == 0:
            assert p[0] == p[1] and r[0] == r[1]
        gold = (q["answer_a"], q["answer_b"])
        l1, l2 = ["ABCDEF".index(t) for t in gold]
        scores = [read(d / "shards/s0" / f"{u}.json") for u in (a, b)]
        contrasts = []
        for arm in ["plain", "plain_middle_rev"]:
            x1, x2 = [s[arm]["raw"] for s in scores]
            contrasts.append((x1[l1] - x1[l2]) - (x2[l1] - x2[l2]))
        if diff == 0:
            assert max(map(abs, contrasts)) <= 0.001
        rows.append(
            {
                "pair": i,
                "options": len(q["options"]),
                "task": q["task"],
                "seconds": q["t_query"],
                "different_images": diff,
                "same_answer": p[0] == p[1],
                "correct": p == gold,
                "rev": r == gold,
                "inverted": p == gold[::-1],
                "branch_ok": sum(l == k for l, k in zip(p, gold)),
                "contrasts": contrasts,
            }
        )
    return rows


def summarize(rows):
    def tab(z):
        return {
            "n": len(z),
            "median_seconds": float(np.median([r["seconds"] for r in z])),
            "median_changed": float(np.median([r["different_images"] for r in z])),
            "identical": sum(not r["different_images"] for r in z),
            "orientation": [
                {
                    "positive": sum(r["contrasts"][j] > 0.001 for r in z),
                    "negative": sum(r["contrasts"][j] < -0.001 for r in z),
                    "same_answer_positive": sum(
                        r["same_answer"] and r["contrasts"][j] > 0.001 for r in z
                    ),
                }
                for j in range(2)
            ],
            **{
                k: sum(r[k] for r in z)
                for k in ["correct", "rev", "inverted", "same_answer", "branch_ok"]
            },
        }

    result = {"all": tab(rows), "rows": rows}
    for k in ["options", "task"]:
        result[k] = {
            str(x): tab([r for r in rows if r[k] == x])
            for x in sorted({r[k] for r in rows})
        }
    result["duration"] = {
        str(a): tab([r for r in rows if a <= r["seconds"] < b])
        for a, b in [(0, 60), (60, 120), (120, 1000)]
        if any(a <= r["seconds"] < b for r in rows)
    }
    return result


def run(study, previous):
    _, _, meta = verify(study)
    old = functools.reduce(
        operator.iadd,
        (records(previous / part, meta) for part in ["dev", "replica"]),
        [],
    )
    new = records(study / "fresh", meta)
    assert (len(old), len(new)) == (209, 60)
    obj = {"prior": summarize(old), "fresh": summarize(new)}
    for name, v in obj.items():
        print(name, v["all"])
        print(
            {
                g: [x["n"], x["correct"], x["same_answer"]]
                for g, x in v["options"].items()
            }
        )
        print(
            {
                g: [x["n"], x["correct"], x["same_answer"]]
                for g, x in v["duration"].items()
            }
        )
    obj["expected_fresh_with_prior_rates"] = {
        field: sum(
            x["n"] * obj["prior"][field][k]["correct"] / obj["prior"][field][k]["n"]
            for k, x in obj["fresh"][field].items()
        )
        for field in ["options", "task"]
    }
    write(study / "distinction.json", obj)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    p.add_argument("previous", type=Path)
    a = p.parse_args()
    run(a.study, a.previous)
