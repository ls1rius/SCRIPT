"""Check every display position and estimate the effect of paired availability."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_lv_coupling import fractional, per_question, stat
from script.run_lv_two import DESIGN, inputs, read, reader, write


def effects(x):
    two, none, first, second = [x[k] for k in ("AB", "LR", "AR", "LB")]
    return {
        "paired_minus_split": two + none - first - second,
        "two_minus_none": 2 * (two - none),
        "one_minus_none": first + second - 2 * none,
        "two_minus_one": 2 * two - first - second,
    }


def audit(views, times, bounds):
    assert set(views) == {"AB", "LR", "AR", "LB"}
    lo, hi = bounds
    target = set(times[1:3])
    pool = set.intersection(*(set(v) for v in views.values()))
    assert len(pool) == 14 and not set(times).intersection(pool)
    for name, v in views.items():
        assert len(v) == len(set(v)) == 16 and sorted(v) == v
        assert [t for t in v if lo <= t < hi] == [
            times["LABR".index(j)] for j in name if j in "AB"
        ]
        assert all(x in target for x in v if lo <= x < hi)
    for i in range(16):
        a, b, c, d = [views[k][i] for k in ["AB", "LR", "AR", "LB"]]
        assert sorted([a, b]) == sorted([c, d])
    return views["AB"].index(times[1])


def report(root):
    assert reader.sha(root / "design.json") == DESIGN
    d = root / "7b"
    reader.clean.verify(d)
    cfg = read(ROOT / read(root / "design.json")["source"] / "design.json")
    eq = ROOT / read(ROOT / cfg["route"] / "design.json")["eq"]
    labels = {r["uid"]: r["gold"] for r in read(eq / "7b_report.json")["rows"]}
    f = d / "shards/s0"
    assert read(d / "control/queue_status.json")["state"] == "complete"
    assert (
        read(f / "progress.json")["completed"] == 99
        and read(f / "gate.json")["delta"] <= 0.05
    )
    jobs, banks, cases, gate, excluded = inputs(root)
    assert (
        read(d / "queries.json") == jobs
        and cases == read(d / "cases.json")
        and excluded == read(d / "excluded.json")
    )
    assert read(f / "anchor.json")["matched"]["presentation"] == gate["times"]
    for name, p in banks.items():
        assert reader.sha(p) == reader.sha(d / "banks" / name)
    choices = {a: [] for a in ("AB", "LR", "AR", "LB")}
    rows = []
    for u, c in cases.items():
        v = read(f / (u + ".json"))
        views = {k: z["presentation"] for k, z in v.items()}
        assert views == jobs[c["key"] + "." + c["bank"]][u]["views"]
        assert len({z["tokens"] for z in v.values()}) == 1
        start = audit(views, c["times"], c["bounds"])
        margin = {}
        ok = {}
        for k, z in v.items():
            y, m, _ = per_question(z, labels[u], c["bounds"])
            choices[k].append(y)
            ok[k] = float(y[:24].mean())
            margin[k] = m
        rows.append(
            {"uid": u, "key": c["key"], "start": start, "ok": ok, "margin": margin}
        )
    keys = [r["key"] for r in rows]
    counter = {a: np.stack(v) for a, v in choices.items()}
    tests = {a: stat(keys, v, 2) for a, v in effects(counter).items()}
    primary = tests["paired_minus_split"]["mean_rule"]
    delta = (
        effects({k: np.array([z["margin"][k] for z in rows]) for k in choices})[
            "paired_minus_split"
        ]
        / 2
    )
    m = fractional(keys, delta / 100)
    stats = {
        "n": len(rows),
        "videos": len(set(keys)),
        "correct": {a: float(v[:, :24].sum() / 24) for a, v in counter.items()},
        "tests": tests,
        "margin": {"mean": m["pp"], "ci": m["ci"], "p": m["p"]},
        "passed": primary["p"] < 0.05 and primary["ci"][0] * primary["ci"][1] > 0,
    }
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "design": DESIGN,
            "stats": stats,
            "rows": rows,
        },
    )
    print(primary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    report(p.parse_args().out.resolve())
