"""Rebuild matched question-vs-donor contrasts from raw model outputs."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_index_answers import exact, read, reader, stat, verify, votes, write


def run(root, mode):
    plan = read(root / mode / "routes.json")
    keys, own, checks = verify(root, mode, plan)
    ids = sorted(plan)
    cfg = read(root / "design.json")
    src = ROOT / cfg["eq"]
    mid = ROOT / read(src / "design.json")["mid"]
    inv = ROOT / cfg["inv"][mode] / mode / "shards/s0"
    labels = {r["uid"]: r["gold"] for r in read(src / (mode + "_report.json"))["rows"]}
    report = read(root / (mode + "_report.json"))
    path = root / (mode + "_report.npz")
    assert report["full"] and report["matrix_sha"] == reader.sha(path)
    with np.load(path) as f:
        assert ids == f["uids"].tolist() and np.array_equal(keys, f["keys"])
        z = {k: f[k] for k in f.files}
    for k, v in own.items():
        assert np.array_equal(z[k], v)
    for direction, inverse in [("F", "B"), ("B", "F")]:
        assert sorted(plan[u]["assign"][direction] for u in ids) == ids
        for i, u in enumerate(ids):
            r = plan[u]
            v = r["assign"][direction]
            other = plan[v]
            assert u != v and other["key"] == r["key"] and other["assign"][inverse] == u
            for t in "HSK":
                if t == "K" or other["clock"]:
                    ans = read(
                        root / mode / "shards/s0" / (t + direction + "_" + u + ".json")
                    )["read"]
                elif direction == "F":
                    base, tag = (mid, "donor64") if t == "H" else (src, "donor_compact")
                    ans = read(
                        base
                        / (mode + "-" + str(r["part"]))
                        / "shards/s0"
                        / (u + ".json")
                    )[tag]
                else:
                    ans = read(
                        inv / (("mid_" if t == "H" else "compact_") + u + ".json")
                    )["inverse"]
                assert ans["presentation"] == other["routed"][t]
                assert np.array_equal(votes(ans, labels[u]), z[t + direction][i])
    tests = report["stats"]["all"]["tests"]
    effects = {}
    for t in "HSK":
        residual = 2 * z[t + "N"] - z[t + "F"] - z[t + "B"]
        effects[t] = stat(keys, residual, 2)
    for pair in ["KH", "KS", "SH"]:
        a, b = pair
        delta = {p: z[a + p] - z[b + p] for p in "NFB"}
        donor = delta["F"] + delta["B"]
        for name, y in [("donor", donor), ("match", 2 * delta["N"] - donor)]:
            ref = tests[pair + "_" + name]
            assert stat(keys, y, 2) == ref
            assert (
                exact([int(y[keys == k, :24].sum()) for k in set(keys)])
                == ref["mean_rule"]["p"]
            )
    out = {
        "source": reader.sha(path),
        "own": checks,
        "donor_checks": len(ids) * 6,
        "own_minus_other": effects,
    }
    write(root / (mode + "_donors_checked.json"), out)
    for k, d in effects.items():
        v = d["mean_rule"]
        print(k, v["pp"], v["ci"], v["p"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["32b", "7b"], required=True)
    opts = p.parse_args()
    run(opts.out.resolve(), opts.mode)
