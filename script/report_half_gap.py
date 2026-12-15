"""Cluster paired tests comparing a geometric early-half view to stored baselines."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_twin_scale import paired
from script.report_twin_capacity_order import interval, metrics, normalized
from script.run_half_gap import DESIGN, data, read, reader, write

TAGS = ("H11", "Q11", "F", "G")


def effects(y):
    if set(y) != set(TAGS):
        raise ValueError("missing arm")
    a = y["H11"]
    return {"H11-" + tag: a - y[tag] for tag in TAGS[1:]} | {"H11": a}


def summarize(rows):
    keys = [r["stem"] for r in rows]
    result = {}
    for metric in ("common_rule", "first", "signed"):
        y = {
            t: np.asarray([[r[t + a][metric] for a in "NB"] for r in rows])
            for t in TAGS
        }
        for tag, v in effects(y).items():
            for arm, x in (
                ("N", v[:, 0]),
                ("B", v[:, 1]),
                ("order", v[:, 0] - v[:, 1]),
            ):
                stat = paired if metric == "common_rule" and tag != "H11" else interval
                result.setdefault(tag, {}).setdefault(arm, {})[metric] = stat(keys, x)
    return result


def run(root):
    prior, src, tasks, groups, meta = data(root)
    d = root / "7b"
    reader.clean.verify(d)
    assert reader.sha(d / "design.json") == DESIGN
    p = read(d / "protocol.json")
    assert p["parent"] == reader.sha(prior / "7b_report.json")
    assert p["previous"] == reader.sha(src / "7b/frozen_hashes.json")
    assert p["audit"] == reader.sha(root / "audit.json")
    assert (
        tasks == read(d / "cases.json")
        and read(d / "control/queue_status.json")["state"] == "complete"
    )
    f = d / "shards/s0"
    assert read(f / "progress.json")["completed"] == len(tasks) == p["questions"]
    name = next(iter(tasks))
    anchor = read(f / (name + ".json"))
    assert all(anchor[a]["raw"] == tasks[name]["archived"][a]["raw"] for a in "NB")
    prev = read(src / "7b_report.json")
    assert prev["complete"] and prev["design"] == reader.sha(src / "design.json")
    old = {r["uid"]: r for r in prev["rows"]}
    rows = []
    for g, ids in groups.items():
        for uid in ids:
            q = meta[uid]
            row = {"uid": uid, "group": g, "stem": normalized(q)}
            assert all(row[k] == old[uid][k] for k in row)
            labels = ["ABCDEF".index(q["answer_" + b]) for b in "ab"]
            logits = []
            for b in "AB":
                u = uid + "_" + b
                v = read(f / ("H11_" + u + ".json"))
                ref = read(prior / "7b/shards/s0" / (u + ".json"))
                for a in "NB":
                    assert (
                        v[a]["tokens"] == ref["E" + a]["tokens"]
                        and v[a]["image_tokens"] == 672
                    )
                    assert len(v[a]["raw"]) == len(q["options"])
                logits.append(v)
            for a in "NB":
                row["H11" + a], _ = metrics(*[v[a]["raw"] for v in logits], *labels)
                for t in TAGS[1:]:
                    row[t + a] = old[uid][t + a]
            rows.append(row)
    assert len(old) == len(rows) == 350 and len({r["stem"] for r in rows}) == 329
    stats = summarize(rows)
    primary = stats["H11-Q11"]["N"]["common_rule"]
    totals = {
        t + a: {m: sum(r[t + a][m] for r in rows) for m in ("first", "common_rule")}
        for t in TAGS
        for a in "NB"
    }
    write(
        root / "report.json",
        {
            "design": DESIGN,
            "at": reader.now(),
            "prior": reader.sha(src / "7b_report.json"),
            "complete": True,
            "passed": primary["ci95"][0] > 0 and primary["sign_p"] < 0.05,
            "totals": totals,
            "stats": stats,
            "rows": rows,
        },
    )
    print(primary, totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out.resolve())
