"""Cluster by question stem, keeping paired A/B outcomes on identical priority rules."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_twin_ties import metrics, normalized, video_interval
from script.run_twin_factor import (
    ANCHORS,
    ARMS,
    DESIGN,
    GROUPS,
    orders,
    read,
    reader,
    source,
    write,
)


def effects(n, f, r, b):
    return {
        "block_minus_local": f - r,
        "block": ((n - r) + (f - b)) / 2,
        "local": ((n - f) + (r - b)) / 2,
        "interaction": n - f - r + b,
        "natural_minus_reverse": n - b,
    }


def summarize(rows):
    keys = [r["stem"] for r in rows]
    res = {
        "n": len(rows),
        "stems": len(set(keys)),
        "totals": {
            a: {k: sum(r[a][k] for r in rows) for k in ("first", "common_rule", "tie")}
            for a in ARMS
        },
    }
    for w in [2, 3]:
        cols = ["N", f"F{w}", f"R{w}", "B"]
        stats = {}
        for field in ("first", "common_rule", "signed"):
            vec = [np.asarray([r[a][field] for r in rows], dtype=float) for a in cols]
            for name, d in effects(*vec).items():
                result = video_interval(keys, d)
                del result["per_video_sum"]
                stats.setdefault(name, {})[field] = result
        exact = effects(
            *(np.stack([r["rules"][a] for r in rows]).sum(axis=0) for a in cols)
        )
        for name, d in exact.items():
            stats[name]["range"] = [float(d.min()), float(d.max())]
            stats[name]["positive"] = int(sum(d > 0))
            assert abs(d.mean() / len(rows) - stats[name]["common_rule"]["mean"]) < 1e-9
        res[str(w)] = stats
    return res


def collect(root, group):
    out = root / group
    assert read(out / "control/queue_status.json")["state"] == "complete"
    reader.clean.verify(out)
    src, ids, meta = source(root, group)
    old = read(src / "cases.json")
    new = read(out / "cases.json")
    saved = read(src / "report.json")
    assert saved["complete"] and read(out / "protocol.json")["design_sha"] == DESIGN
    assert (
        read(out / "pilot.json") == ids
        and (out / "frames").resolve() == (src / "frames").resolve()
    )
    folder = out / "shards/s0"
    assert read(folder / "progress.json")["completed"] == 2 * len(ids)
    rows = []
    for pair in ids:
        m = meta[pair]
        y, z = ["ABCDEF".index(m["answer_" + k]) for k in "ab"]
        branches = []
        for branch in "AB":
            u = pair + "_" + branch
            case = new[u]
            assert (
                case["arms"] == orders(old[u]["arms"]["plain"])
                and case["untimed"] == ARMS
            )
            assert case["question"] == m["question"] and case["options"] == m["options"]
            prev = read(src / "shards/s0" / (u + ".json"))
            obs = read(folder / (u + ".json"))
            for a, origin in ANCHORS.items():
                assert obs[a]["raw"] == prev[origin]["raw"]
                assert (obs[a]["seconds"] is not None) == (u == ids[0] + "_A")
            assert list(obs) == ARMS and len({obs[a]["tokens"] for a in ARMS}) == 1
            assert all(
                obs[a]["image_tokens"] == 672
                and len(obs[a]["raw"]) == len(m["options"])
                for a in ARMS
            )
            branches.append(obs)
        row = {
            "id": pair,
            "stem": normalized(m),
            "group": group,
            "rules": {},
            "options": len(m["options"]),
        }
        for arm in ARMS:
            row[arm], row["rules"][arm] = metrics(
                branches[0][arm]["raw"], branches[1][arm]["raw"], y, z
            )
        rows.append(row)
    return rows


def run(root):
    rows = [r for group in GROUPS for r in collect(root, group)]
    assert len({r["id"] for r in rows}) == len(rows) == 350
    prior = read(ROOT / read(root / "design.json")["study"] / "aggregate.json")
    byid = {r["id"]: r for r in prior["rows"]}
    assert all(
        r[k]["first"] == byid[r["id"]]["ok"][origin]
        for r in rows
        for k, origin in ANCHORS.items()
    )
    groups = {
        "all": rows,
        "old": [r for r in rows if r["group"] in GROUPS[:2]],
        **{g: [r for r in rows if r["group"] == g] for g in GROUPS[2:]},
    }
    stats = {g: summarize(v) for g, v in groups.items()}
    for r in rows:
        del r["rules"]
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "design_sha": DESIGN,
            "complete": True,
            "stats": stats,
            "rows": rows,
        },
    )
    for name, s in stats.items():
        print(
            name,
            s["n"],
            s["2"]["block_minus_local"],
            s["3"]["block_minus_local"]["common_rule"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
