"""Video-paired readout interactions with common priority orders and influence."""

import argparse
import sys
from collections import Counter
from itertools import permutations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_recent_replica import exact
from script.read_prefix_delay import (
    contrast,
    evidence,
    read,
    reader,
    video_interval,
    write,
)
from script.read_recent_replica import supported
from script.run_equal_ties import tied

ORDERS = list(permutations(range(4)))


def measure(rows, phases):
    by_id = {}
    for r in rows:
        u = r["uid"]
        item = by_id.setdefault(
            u, {"key": r["key"], "ok": {}, "credit": {}, "priorities": {}}
        )
        assert r["key"] == item["key"] and r["phase"] in phases
        for a, raw in r["raw"].items():
            tag = r["phase"] + "_" + a
            assert tag not in item["ok"]
            gold = "ABCD".index(r["answer"])
            winners = tied(raw)
            vals = np.array(
                [
                    int(next(i for i in order if i in winners) == gold)
                    for order in ORDERS
                ]
            )
            z = evidence(raw, r["answer"])
            assert vals[0] == z["accuracy"] and abs(vals.mean() - z["credit"]) < 1e-9
            item["ok"][tag] = z["accuracy"]
            item["credit"][tag] = z["credit"]
            item["priorities"][tag] = vals
    paired = list(by_id.values())
    comparisons = {}

    def evaluate(name, terms):
        hard = contrast(paired, terms)
        d = [
            sum(item["credit"][tag] * w for tag, w in terms.items()) for item in paired
        ]
        v = video_interval([r["key"] for r in paired], d)
        effects = Counter()
        counts = Counter()
        pr = np.zeros(24, dtype=np.int64)
        for row in paired:
            effects[row["key"]] += sum(row["ok"][k] * c for k, c in terms.items())
            counts[row["key"]] += 1
            pr += sum(row["priorities"][k] * c for k, c in terms.items())
        assert hard["video_sign_flip_p"] == exact(list(effects.values()))
        assert (
            pr[0] == hard["net"] == sum(effects.values())
            and abs(pr.mean() - sum(d)) < 1e-7
        )
        loo = [
            100 * (hard["net"] - val) / (len(paired) - counts[k])
            for k, val in effects.items()
        ]
        comparisons[name] = {
            "ok": hard,
            "credit": v,
            "priority_range": [int(pr.min()), int(pr.max())],
            "drop_one_pp": [min(loo), max(loo)],
            "per_video": dict(effects),
        }

    totals = {}
    for p in phases:
        part = [r for r in rows if r["phase"] == p]
        assert len(part) == len(paired)
        totals[p] = {
            f: {a: sum(r[f][a] for r in part) for a in part[0]["raw"]}
            for f in ("hits", "ok", "credit")
        }
        for a, b in [
            ("uniform", "global"),
            ("local", "uniform"),
            ("last", "uniform"),
            ("local", "global"),
            ("last", "global"),
        ]:
            evaluate(p + "_" + a + "_vs_" + b, {p + "_" + a: 1, p + "_" + b: -1})
    for p in phases:
        if p != "E30":
            evaluate(
                "early_vs_" + p,
                {
                    "E30_uniform": 1,
                    "E30_global": -1,
                    p + "_uniform": -1,
                    p + "_global": 1,
                },
            )
    primary = comparisons["early_vs_L600"]["ok"]
    return {
        "totals": totals,
        "contrasts": comparisons,
        "primary": primary,
        "meets_rule": supported(primary),
    }


def pilot(root):
    obj = read(root / "report.json")
    raw = {}
    for part in root.glob("part-*"):
        reader.clean.verify(part)
        for qs in read(part / "cases.json").values():
            for u in qs:
                raw[u] = read(part / "shards/s0" / (u + ".json"))
    rows = obj["rows"]
    assert len(rows) == 222 and obj["complete"]
    for r in rows:
        r["raw"] = {
            a: (
                r["reference"] if a == "global" else raw[r["uid"]][r["phase"] + "_" + a]
            )["raw"]
            for a in r["ok"]
        }
        for a, v in r["raw"].items():
            assert evidence(v, r["answer"])["accuracy"] == r["ok"][a]
    result = measure(rows, ["E30", "L600"])
    sweep = []
    for threshold in range(17):
        selected = [r for r in rows if r["recent"]["global"] >= threshold]
        net = {
            p: sum(
                r["ok"]["local"] - r["ok"]["global"]
                for r in selected
                if r["phase"] == p
            )
            for p in ("E30", "L600")
        }
        sweep.append(
            {
                "minimum": threshold,
                "selected": len(selected),
                "per_phase_net": net,
                "net": sum(net.values()),
            }
        )
    write(root / "exploratory.json", {"at": reader.now(), "sweep": sweep, **result})
    print(result["primary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    pilot(p.parse_args().out.resolve())
