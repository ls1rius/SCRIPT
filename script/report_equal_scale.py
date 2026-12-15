"""Paired memory and matching contrasts for an equal-byte experiment."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_mid_ties import choices, original
from script.report_reference_mask import contrast
from script.report_suffix_qa import compare_arms, outcomes
from script.run_equal_scale import DESIGN, LEASE, read, reader, tasks, write

ARMS = ("mid", "donor64", "compact", "donor_compact", "matched", "rotated")
EFFECTS = {
    "direct": {"compact": 1, "mid": -1},
    "interaction": {"compact": 1, "mid": -1, "donor_compact": -1, "donor64": 1},
    "quality": {"compact": 1, "matched": -1},
    "quality_interaction": {
        "compact": 1,
        "matched": -1,
        "donor_compact": -1,
        "rotated": 1,
    },
    "pair": {"compact": 1, "donor_compact": -1},
    "pair64": {"mid": 1, "donor64": -1},
    "pair192": {"matched": 1, "rotated": -1},
}


def identities(x):
    assert x["interaction"] == x["pair"] - x["pair64"]
    assert x["quality_interaction"] == x["pair"] - x["pair192"]


def summarize(rows, detail):
    r = compare_arms(rows, detail, ARMS, EFFECTS, "direct", identities)
    t = r["tests"]["interaction"]
    r["both"] = r["passed"] and t["ci_pp"][0] > 0 and t["video_sign_flip_p"] < 0.05
    return r


def validate(z, q, *, projection_audit=None):
    assert set(z) == set(q["views"])
    for a, v in z.items():
        assert v["presentation"] == q["views"][a] and v["image_tokens"] == 1344
        assert len(v["presentation"]) == len(set(v["presentation"])) == 16
        if v["original"] != v["roundtrip"]:
            assert projection_audit is not None
            projection_audit(a, v)
        assert np.isfinite(v["projected"]).all() and np.allclose(
            np.subtract(v["raw"], v["raw"][0]),
            np.subtract(v["original"], v["original"][0]),
            rtol=0,
            atol=1e-5,
        )


def analyze(root, mode):
    tie = ROOT / "workdirs/online-mid-ties-20261213-r1" / "checked.npz"
    assert (
        reader.sha(tie)
        == "07c09884489f440eb360751965a7b0b05a6ac79c52c13df0533f035ef0124481"
    )
    with np.load(tie) as t:
        verified = dict(zip(t["uids"], t[mode], strict=True))
    rows = []
    gates = []
    for i, mid, old, links, jobs, paths, first in tasks(root):
        d = root / f"{mode}-{i}"
        base = mid / f"{mode}-{i}"
        for path in (d, base):
            reader.clean.verify(path)
            assert read(path / "control/queue_status.json")["state"] == "complete"
        assert (
            reader.sha(d / "design.json") == DESIGN and read(d / "queries.json") == jobs
        )
        assert (
            read(d / "protocol.json")["model"] == read(base / "protocol.json")["model"]
        )
        f = d / "shards/s0"
        assert read(f / "progress.json")["completed"] == sum(map(len, jobs.values()))
        for k, path in paths.items():
            assert (d / "banks" / k).resolve() == path.resolve()
        gate = read(f / "gate.json")
        control = read(f / "control64.json")
        validate(control, jobs.pop("_control64")["control64"])
        ref = read(base / "shards/s0" / (first + ".json"))["mid"]
        assert gate["delta"] == 0 and control["matched"]["raw"] == ref["raw"]
        gates.append({**gate, "first": first})
        for k, qs in jobs.items():
            labels = read(links[k][0] / "evaluation.json")
            for u, q in qs.items():
                name = u + ".json"
                z = read(f / name)
                validate(z, q)
                prev = read(base / "shards/s0" / name)
                high = (
                    read(old / "shards/s0" / name)
                    if mode == "32b"
                    else original(links[k], u)
                )
                gold = "ABCD".index(labels[u]["answer"])
                assert labels[u]["video"] == k
                assert (
                    len(
                        {
                            v["tokens"]
                            for v in [*z.values(), prev["mid"], high["matched"]]
                        }
                    )
                    == 1
                )
                records = {**prev, **high, **z}
                row = outcomes({a: records[a]["raw"] for a in ARMS}, gold, ARMS)
                v = verified.pop(u)
                fp = {}
                for a, j in zip(
                    ("mid", "donor64", "matched", "rotated"), (1, 3, 2, 4), strict=True
                ):
                    assert v[0, j] == row["ok"][a]
                    fp[a] = int(v[-1, j])
                for a, r in z.items():
                    fp[a] = int(choices(r["raw"], r["projected"], gold)[-1])
                rows.append({"key": k, "uid": u, **row, "fp": fp})
    assert not verified and len(rows) == 1274 and len(gates) == 2
    stats = summarize(rows, True)
    alt = summarize([{"key": r["key"], "ok": r["fp"]} for r in rows], False)
    write(
        root / f"{mode}_report.json",
        {
            "complete": True,
            "design": DESIGN,
            "at": reader.now(),
            "all": stats,
            "fp": alt,
            "rows": rows,
            "gates": gates,
        },
    )
    print(mode, stats["totals"], stats["both"], flush=True)


def combined(root):
    src = {m: read(root / f"{m}_report.json") for m in LEASE}
    assert all(v["complete"] and v["design"] == DESIGN for v in src.values())
    result = {}
    for field in ["ok", "fp"]:
        rows = []
        for a, b in zip(src["7b"]["rows"], src["32b"]["rows"], strict=True):
            assert all(a[k] == b[k] for k in ("key", "uid", "gold"))
            rows.append(
                {"key": a["key"], "ok": {m: b[field][m] - a[field][m] for m in ARMS}}
            )
        tests = {k: contrast(rows, t) for k, t in EFFECTS.items()}
        identities({k: v["net"] for k, v in tests.items()})
        result[field] = tests
    write(
        root / "report.json",
        {
            "complete": True,
            "design": DESIGN,
            "at": reader.now(),
            "by_reader": {m: {k: s[k] for k in ("all", "fp")} for m, s in src.items()},
            "interactions": result,
        },
    )


def watch(root):
    remaining = set(LEASE)
    while remaining:
        for mode in sorted(remaining):
            status = [
                root / f"{mode}-{i}" / "control/queue_status.json" for i in range(2)
            ]
            states = [read(f)["state"] if f.exists() else "pending" for f in status]
            if "failed" in states:
                raise RuntimeError((mode, states))
            if states == ["complete", "complete"]:
                analyze(root, mode)
                remaining.remove(mode)
        if remaining:
            time.sleep(15)
    combined(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--mode", choices=["watch", "7b", "32b", "both"], default="watch")
    a = p.parse_args()
    root = a.out.resolve()
    assert reader.sha(root / "design.json") == DESIGN
    if a.mode == "watch":
        watch(root)
    elif a.mode == "both":
        combined(root)
    else:
        analyze(root, a.mode)
