"""Tie sensitivity and within-pair score contrasts on all 350 TwinPast pairs."""

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.fetch_order_extension import normalized
from script.run_order_extension import read, reader, verify, write
from script_core.order_cross import video_interval

ARMS = ["plain", "plain_middle_rev"]
ORDER = np.array(list(itertools.permutations(range(6))))


def metrics(a, b, y, z):
    if y == z or not len(a) == len(b) or not np.isfinite([a, b]).all():
        raise ValueError("invalid pair")
    decisions = []
    probs = []
    for logits, correct in [(a, y), (b, z)]:
        tops = np.flatnonzero(np.asarray(logits) == max(logits))
        decisions.append(
            ORDER[np.arange(len(ORDER)), np.isin(ORDER, tops).argmax(1)] == correct
        )
        probs.append(float(correct in tops) / len(tops))
    signed = float(a[y] - a[z] - b[y] + b[z])
    both = decisions[0] & decisions[1]
    return {
        "tie": int(any(v.count(max(v)) > 1 for v in (a, b))),
        "first": int(both[0]),
        "common_rule": float(both.mean()),
        "separate": float(np.prod(probs)),
        "signed": signed,
        "assignment": 1.0 if signed > 0.001 else 0.0 if signed < -0.001 else 0.5,
    }, both


def summarize(group):
    result = {"pairs": len(group), "n_stems": len({r["stem"] for r in group})}
    for arm in ARMS:
        result[arm] = {k: sum(r[arm][k] for r in group) for k in group[0][arm]}
    d = np.stack([r["diff"] for r in group]).sum(0)
    result.update(min_net=int(d.min()), max_net=int(d.max()), positive=int(sum(d > 0)))
    result["deltas"] = {}
    for field in ("first", "common_rule", "separate", "signed", "assignment"):
        v = video_interval(
            [r["stem"] for r in group],
            [r[ARMS[0]][field] - r[ARMS[1]][field] for r in group],
        )
        del v["per_video_sum"]
        result["deltas"][field] = v
    return result


def run(study, untimed):
    spec, _, meta = verify(study)
    prior = {r["id"]: r for r in read(study / "aggregate.json")["rows"]}
    rows = []
    for group in ("dev", "replica", "fresh", "additional"):
        root = (study if group in ("fresh", "additional") else untimed) / group
        reader.clean.verify(root)
        assert read(root / "report.json")["complete"]
        cases = read(root / "cases.json")
        ids = read(root / "pilot.json")
        assert ids == (
            spec[group] if group != "additional" else spec["pilot"] + spec["repeats"]
        )
        for pair in ids:
            m = meta[pair]
            a, b = ["ABCDEF".index(m["answer_" + x]) for x in "ab"]
            results = []
            for branch in "AB":
                uid = pair + "_" + branch
                q = cases[uid]
                x, y = [q["arms"][arm] for arm in ARMS]
                assert (
                    len(x) == 8
                    and y == x[:1] + x[-2:0:-1] + x[-1:]
                    and set(q["untimed"]) == set(ARMS)
                )
                assert q["question"] == m["question"] and q["options"] == m["options"]
                data = read(root / "shards/s0" / (uid + ".json"))
                for k in ARMS:
                    assert (
                        len(data[k]["raw"]) == len(m["options"])
                        and data[k]["image_tokens"] == 672
                    )
                    assert (
                        "ABCDEF"[np.argmax(data[k]["raw"])]
                        == prior[pair]["pred"][branch][k]
                    )
                results.append(data)
            row = {
                "id": pair,
                "stem": normalized(m),
                "group": group,
                "options": len(m["options"]),
            }
            rules = []
            for arm in ARMS:
                row[arm], outcome = metrics(
                    results[0][arm]["raw"], results[1][arm]["raw"], a, b
                )
                assert row[arm]["first"] == prior[pair]["ok"][arm]
                rules.append(outcome.astype(int))
            row["diff"] = rules[0] - rules[1]
            rows.append(row)
    assert len(rows) == len({r["id"] for r in rows}) == 350
    results = {
        name: summarize(group)
        for name, group in [
            ("all", rows),
            ("fresh", [r for r in rows if r["group"] == "fresh"]),
            ("two", [r for r in rows if r["options"] == 2]),
            ("more", [r for r in rows if r["options"] > 2]),
            ("no_ties", [r for r in rows if all(not r[k]["tie"] for k in ARMS)]),
        ]
    }
    for r in rows:
        del r["diff"]
    return {"at": reader.now(), "summary": results, "rows": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["study", "untimed", "out"]:
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    data = run(a.study, a.untimed)
    write(a.out, data)
    for k, v in data["summary"].items():
        print(
            k,
            v["pairs"],
            v["min_net"],
            v["max_net"],
            v["positive"],
            v["deltas"]["common_rule"],
            v["deltas"]["signed"],
        )
