"""Separate losing the input distinction from the response to temporal order."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from script.run_online_pilot import read, write


def stratify(root, distinction):
    labels = {
        r["pair_id"]: r
        for r in map(json.loads, (root / "meta/data.jsonl").read_text().splitlines())
    }
    ids = read(root / "pilot.json")
    plan = read(root / "protocol.json")
    if not read(root / "report.json")["complete"]:
        raise ValueError("incomplete")
    pred = read(root / "predictions.json")
    diff = read(distinction)["cases"]
    assert sorted(ids) == sorted(diff)
    groups = defaultdict(list)
    cases = read(root / "cases.json")
    for u in ids:
        sites = set(diff[u]["changed"])
        a, b = [cases[u + "_" + side] for side in "AB"]
        assert all(
            a[k] == b[k] for k in ["question", "options", "times", "arms", "clock"]
        )
        early, late = [
            bool(sites.intersection(idx))
            for idx in (a["arms"]["spread16"][:8], a["arms"]["spread16"][8:])
        ]
        row = {}
        for arm in plan["arms"]:
            choices = [pred[u + "_" + side][arm] for side in "AB"]
            if not sites.intersection(a["arms"][arm]):
                assert choices[0] == choices[1]
            row[arm] = choices == [labels[u]["answer_" + side] for side in "ab"]
        group = {
            (1, 0): "early_only",
            (0, 1): "late_only",
            (1, 1): "both",
            (0, 0): "neither",
        }[(early, late)]
        groups[group].append(row)
        groups["all"].append(row)
    result = {}
    for group, rows in groups.items():
        result[group] = {
            "n": len(rows),
            "pair_correct": {arm: sum(r[arm] for r in rows) for arm in plan["arms"]},
            "wins": sum(r["spread16"] and not r["reverse"] for r in rows),
            "losses": sum(r["reverse"] and not r["spread16"] for r in rows),
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("distinction", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    res = stratify(a.root, a.distinction)
    write(a.output, res)
    print(res)
