"""Pair short and long span permutations within each inversion count."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_twin_ties import metrics, normalized, video_interval
from script.run_twin_factor import source
from script.run_twin_span import (
    ARMS,
    DESIGN,
    GROUPS,
    orientation,
    prior,
    read,
    reader,
    span_orders,
    write,
)


def effects(s7, l7, s8, l8):
    return {
        "span": ((s7 - l7) + (s8 - l8)) / 2,
        "seven": s7 - l7,
        "eight": s8 - l8,
        "count": ((s7 - s8) + (l7 - l8)) / 2,
    }


def summarize(rows):
    keys = [r["stem"] for r in rows]
    result = {
        "n": len(rows),
        "stems": len(set(keys)),
        "mirror": sum(r["orientation"] for r in rows),
        "totals": {
            a: {k: sum(r[a][k] for r in rows) for k in ("first", "common_rule", "tie")}
            for a in ARMS
        },
    }
    for k in ("first", "common_rule", "signed"):
        values = [np.array([r[a][k] for r in rows], float) for a in ARMS[1:]]
        for name, v in effects(*values).items():
            stats = video_interval(keys, v)
            del stats["per_video_sum"]
            result.setdefault(name, {})[k] = stats
    sums = [np.stack([r["rules"][a] for r in rows]).sum(axis=0) for a in ARMS[1:]]
    for name, z in effects(*sums).items():
        assert abs(z.mean() / len(rows) - result[name]["common_rule"]["mean"]) < 1e-9
        result[name]["range"] = [float(z.min()), float(z.max())]
        result[name]["positive"] = int((z > 0).sum())
    result["passed"] = result["span"]["common_rule"]["ci"][0] > 0 and all(
        result[n]["common_rule"]["mean"] > 0 for n in ("seven", "eight")
    )
    return result


def collect(root, g):
    d = root / g
    old = prior(root)
    prev = old / g
    assert read(d / "control/queue_status.json")["state"] == "complete"
    assert read(d / "protocol.json")["design_sha"] == DESIGN
    reader.clean.verify(d)
    reader.clean.verify(prev)
    _, ids, labels = source(old, g)
    assert ids == read(d / "pilot.json")
    cases = read(d / "cases.json")
    base = read(prev / "cases.json")
    assert (d / "frames").resolve() == (prev / "frames").resolve()
    f = d / "shards/s0"
    assert read(f / "progress.json")["completed"] == 2 * len(ids)
    rows = []
    for pair in ids:
        m = labels[pair]
        y, z = ["ABCDEF".index(m["answer_" + s]) for s in "ab"]
        branches = []
        for br in "AB":
            uid = pair + "_" + br
            q = cases[uid]
            assert (
                q["arms"] == span_orders(pair, base[uid]["arms"]["N"])
                and q["untimed"] == ARMS
            )
            assert q["question"] == m["question"] and q["options"] == m["options"]
            v = read(f / (uid + ".json"))
            assert list(v) == ARMS and len({v[a]["tokens"] for a in ARMS}) == 1
            assert all(
                v[a]["image_tokens"] == 672 and len(v[a]["raw"]) == len(m["options"])
                for a in ARMS
            )
            assert (
                v["N"]["raw"] == read(prev / "shards/s0" / (uid + ".json"))["N"]["raw"]
            )
            assert (v["N"]["seconds"] is not None) == (uid == ids[0] + "_A")
            branches.append(v)
        r = {
            "id": pair,
            "stem": normalized(m),
            "group": g,
            "orientation": orientation(pair),
            "rules": {},
        }
        for a in ARMS:
            r[a], r["rules"][a] = metrics(
                branches[0][a]["raw"], branches[1][a]["raw"], y, z
            )
        rows.append(r)
    return rows


def run(root):
    rows = [r for g in GROUPS for r in collect(root, g)]
    assert len(rows) == len({r["id"] for r in rows}) == 350
    previous = {r["id"]: r["N"] for r in read(prior(root) / "report.json")["rows"]}
    assert all(r["N"] == previous[r["id"]] for r in rows)
    groups = {
        "all": rows,
        "old": [r for r in rows if r["group"] in GROUPS[:2]],
        **{g: [r for r in rows if r["group"] == g] for g in GROUPS[2:]},
    }
    stats = {g: summarize(sub) for g, sub in groups.items()}
    for r in rows:
        del r["rules"]
    write(
        root / "report.json",
        {
            "complete": True,
            "at": reader.now(),
            "design_sha": DESIGN,
            "stats": stats,
            "rows": rows,
        },
    )
    print(stats["all"]["span"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
