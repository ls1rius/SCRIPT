"""Separate duration mismatch from nonuniform slot spacing on the LVBench endpoint."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_interval_read import contrast, hit_mass, read, reader, solve, write
from script_core.interval_time import reweight, scale_prior, timing_prior


def summarize(rows):
    return {
        "n": len(rows),
        "totals": {a: sum(r["ok"][a] for r in rows) for a in rows[0]["ok"]},
        "tests": {
            a: contrast(rows, {"time": 1, a: -1})
            for a in ["raw", "dp", "scale", "nms", "noquery"]
        },
    }


def run(root):
    assert (
        reader.sha(root / "design.json")
        == "1c523ec13f547fcfd8fe519767c11bc03eba213b46c902e0aafe310c1f53208b"
    )
    cfg = read(root / "design.json")
    source = ROOT / cfg["source"]
    base = ROOT / read(source / "design.json")["source"]
    training = read(ROOT / cfg["labels"] / "matches.json")["train"]
    duration = [g["hi"] - g["lo"] for g in training]
    assert len(duration) == 1067
    archive = read(source / "readouts.json")["rows"]
    folder = base / "gpu/shards/s0"
    configs = read(folder / "builds.json")
    priors = {}
    selections = {}
    for k, spec in configs.items():
        q = read(folder / f"{k}.json")
        ts = q["times"]
        prior, p = timing_prior(ts, spec["n"], duration)
        byscale = scale_prior(prior)
        blind = solve(prior, 16)[0]
        priors[k] = {
            "estimated_storage": p,
            "one_given_stored": float(np.trace(prior)),
            "n": spec["n"],
        }
        for u, s in zip(q["uids"], q["key8"], strict=True):
            if u not in archive:
                continue
            baseline = archive[u]["ids"]
            assert (
                sorted(np.argsort(-np.array(s), kind="stable")[:16]) == baseline["raw"]
            )
            ids = {a: baseline[a] for a in ["raw", "dp", "nms"]}
            ids["noquery"] = blind
            for a, law in [("scale", byscale), ("time", prior)]:
                w = reweight(s, law)
                points, val = solve(w, 16)
                assert all(val + 1e-10 >= hit_mass(w, v) for v in ids.values())
                ids[a] = points
            selections[u] = {"uid": u, "key": k, "ids": ids}
    assert len(selections) == len(archive) == 1096
    write(root / "readouts.json", {"priors": priors, "rows": selections})
    labels = {}
    for f in base.glob("part-*"):
        labels.update(read(Path(read(f / "protocol.json")["old"]) / "evaluation.json"))
    prior_rows = {r["uid"]: r for r in read(source / "report.json")["rows"]}
    rows = []
    times = {k: read(folder / f"{k}.json")["times"] for k in configs}
    for u, r in selections.items():
        g = labels[u]
        if not g["bounds"]:
            continue
        lo, hi = g["bounds"]
        t = times[g["video"]]
        assert g["video"] == r["key"]
        valid = {i for i, v in enumerate(t) if lo <= v < hi}
        ok = {a: int(bool(valid.intersection(ids))) for a, ids in r["ids"].items()}
        assert all(ok[a] == prior_rows[u]["ok"][a] for a in ["raw", "dp", "nms"])
        rows.append({**r, "ok": ok, "slots": len(valid)})
    assert len(rows) == 1089
    totals = summarize(rows)
    bins = {}
    for lo, hi in [(0, 0), (1, 1), (2, 3), (4, 192)]:
        group = [r for r in rows if lo <= r["slots"] <= hi]
        bins[str(lo)] = summarize(group)
    passed = all(
        totals["tests"][a]["ci_pp"][0] > 0
        and totals["tests"][a]["video_sign_flip_p"] < 0.05
        for a in ["raw", "dp"]
    )
    write(
        root / "report.json",
        {
            "complete": True,
            "at": reader.now(),
            "passed": passed,
            "all": totals,
            "bins": bins,
            "rows": rows,
        },
    )
    print(
        totals["totals"],
        totals["tests"]["raw"],
        totals["tests"]["dp"],
        {a: v["totals"] for a, v in bins.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
