"""Audit a within-bank insertion test. Annotations are only an offline proxy."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_index_route import checked, choices, stat, validate
from script.run_missed_evidence import DESIGN, inputs, read, reader, write

ARMS = ("target", "placebo", "base")


def describe(keys, data):
    if data.shape != (len(keys), 3, 25) or len(set(keys)) < 2:
        raise ValueError("expected multiple video clusters and all arms")
    return {
        "questions": len(keys),
        "videos": len(set(keys)),
        "totals": {
            name: {
                "default": int(y[:, 0].sum()),
                "mean": float(y[:, :24].sum() / 24),
                "projection": int(y[:, -1].sum()),
            }
            for name, y in zip(ARMS, data.transpose(1, 0, 2), strict=True)
        },
        "tests": {
            ARMS[i] + "-" + ARMS[j]: stat(keys, data[:, i] - data[:, j])
            for i, j in [(0, 1), (0, 2), (1, 2)]
        },
    }


def audit(root, check):
    jobs, banks, selection, anchors = inputs(root)
    d = root / "7b"
    reader.clean.verify(d)
    assert reader.sha(d / "design.json") == DESIGN
    for name, z in (("anchors", anchors), ("selection", selection), ("queries", jobs)):
        assert read(d / (name + ".json")) == z
    for name, path in banks.items():
        assert (d / "banks" / name).resolve(strict=True) == path
    src = ROOT / read(root / "design.json")["source"]
    spec = read(src / "design.json")
    ref = ROOT / spec["eq"] / "7b_report.json"
    assert reader.sha(ref) == spec["eq_sha"]["7b"]
    labels = {r["uid"]: r for r in read(ref)["rows"]}
    f = d / "shards/s0"
    assert read(f / "gate.json")["delta"] == 0
    for arm, anc in anchors.items():
        u = anc["uid"]
        got = read(f / (u + ".json"))
        validate(got, jobs[arm + "_control"][u])
        assert got["matched"]["raw"] == anc["raw"]
    if not check:
        assert (
            read(d / "control/queue_status.json")["state"] == "complete"
            and read(f / "progress.json")["completed"] == 298
        )
    ids = []
    output = []
    exceptions = []
    for u, z in selection.items():
        path = f / (u + ".json")
        assert z["key"] == labels[u]["key"]
        if check and not path.exists():
            continue
        views = jobs["index_missed_" + z["key"]][u]["views"]
        assert set(read(path)) == set(ARMS)
        row = [checked(path, t, views[t], exceptions) for t in ARMS]
        assert len({v["tokens"] for v in row}) == 1
        output.append(
            [choices(v["raw"], v["projected"], labels[u]["gold"]) for v in row]
        )
        ids.append(u)
    if check:
        print(
            "verified",
            len(ids),
            "completed triples",
            len(exceptions),
            "projection boundaries",
        )
        return
    assert len(ids) == 296
    x = np.asarray(output)
    keys = np.array([selection[u]["key"] for u in ids])
    masks = {
        "all": np.ones(len(ids), bool),
        "same_position": [selection[u]["gap"] == 0 for u in ids],
        "short": [selection[u]["duration"] <= 60 for u in ids],
        "single": [selection[u]["stored"] == 1 for u in ids],
    }
    stats = {t: describe(keys[v], x[v]) for t, v in masks.items()}
    primary = stats["all"]["tests"]["target-placebo"]["mean_rule"]
    np.savez_compressed(root / "paired.npz", uids=ids, keys=keys, arms=ARMS, answers=x)
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "design": DESIGN,
            "offline_only": True,
            "passed": primary["ci"][0] > 0 and primary["p"] < 0.05,
            "matched_parent": "see independent match.json",
            "stats": stats,
            "exceptions": exceptions,
        },
    )
    print(primary, flush=True)


def match(root):
    cfg = read(root / "design.json")
    assert reader.sha(root / "design.json") == DESIGN
    src = ROOT / cfg["source"] / "7b"
    folder = src / "shards/s0"
    while read(folder / "progress.json")["completed"] < 1810:
        assert read(src / "control/queue_status.json")["state"] == "running"
        time.sleep(20)
    assert reader.sha(src / "frozen_hashes.json") == cfg["frozen"]
    assert read(root / "report.json")["design"] == DESIGN
    for path in (root / "7b", src):
        reader.clean.verify(path)
    ids = read(root / "7b/selection.json")
    assert len(ids) == 296
    diff = {k: [] for k in ("presentation", "tokens", "raw", "original", "projected")}
    for u in ids:
        base = read(root / "7b/shards/s0" / (u + ".json"))["base"]
        parent = read(folder / ("KN_" + u + ".json"))["read"]
        for k, v in diff.items():
            if base[k] != parent[k]:
                v.append(u)
    passed = not any(diff[t] for t in diff if t != "projected")
    write(
        root / "match.json",
        {
            "at": reader.now(),
            "count": len(ids),
            "differences": diff,
            "same_raw_input": passed,
        },
    )
    assert passed
    print("replicated", len(ids), "raw scores", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--match", action="store_true")
    g.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.match:
        match(a.out.resolve())
    else:
        audit(a.out.resolve(), a.check)
