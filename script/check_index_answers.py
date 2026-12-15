"""Reconstruct own outcomes from pre-softmax scores and test the reader interaction."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_missed_evidence import exact, votes
from script.report_index_route import DESIGN, read, reader, stat, write


def verify(root, mode, plan):
    cfg = read(root / "design.json")
    report = read(root / (mode + "_own.json"))
    path = root / (mode + "_own.npz")
    assert reader.sha(path) == report["matrix_sha"] and report["design"] == DESIGN
    eq = ROOT / cfg["eq"]
    mid = ROOT / read(eq / "design.json")["mid"]
    labels = {z["uid"]: z["gold"] for z in read(eq / (mode + "_report.json"))["rows"]}
    assert labels.keys() == plan.keys()
    f = root / mode / "shards/s0"
    with np.load(path) as z:
        ids = z["uids"].tolist()
        assert ids == sorted(plan)
        keys = z["keys"]
        assert np.array_equal(keys, [plan[u]["key"] for u in ids])
        buf = {k: z[k] for k in ("KN", "HN", "SN", "KX", "HX", "SX")}
    for i, u in enumerate(ids):
        row = plan[u]
        loc = mode + "-" + str(row["part"])
        for t, tag, base in [
            ("H", "mid", mid),
            ("S", "compact", eq),
            ("K", None, None),
        ]:
            if base:
                before = read(base / loc / "shards/s0" / (u + ".json"))[tag]
            else:
                name = "KX_" if row["clock"] else "KN_"
                before = read(f / (name + u + ".json"))["read"]
            after = (
                read(f / (t + "N_" + u + ".json"))["read"] if row["clock"] else before
            )
            for code, item, key in [("N", after, "routed"), ("X", before, "semantic")]:
                assert item["presentation"] == row[key][t]
                assert np.array_equal(votes(item, labels[u]), buf[t + code][i])
    y = buf["KN"] - buf["HN"]
    p = exact([int(y[keys == k, :24].sum()) for k in sorted(set(keys))])
    ref = report["stats"]["all"]["tests"]["KH"]
    assert p == ref["mean_rule"]["p"] and stat(keys, y) == ref
    d = y[:, 0]
    return (
        keys,
        buf,
        {
            "default_gain": int((d == 1).sum()),
            "default_loss": int((d == -1).sum()),
            "p": p,
            "checked": 6 * len(ids),
        },
    )


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    plan = read(root / "7b/routes.json")
    assert plan == read(root / "32b/routes.json")
    keys, x, a = verify(root, "7b", plan)
    k, y, b = verify(root, "32b", plan)
    assert np.array_equal(keys, k)
    clock = np.array([plan[u]["clock"] for u in sorted(plan)])
    parts = {}
    for i, j in ("KH", "KS", "SH"):
        s = i + "N"
        t = j + "N"
        delta = y[s] - y[t] - (x[s] - x[t])
        joint = x[s] * y[s] - x[t] * y[t]
        parts[i + j] = {
            "difference": stat(keys, delta),
            "joint": stat(keys, joint),
            "no_clock": stat(keys[~clock], delta[~clock]),
            "clock": stat(keys[clock], delta[clock]),
            "semantic32": stat(keys, y[i + "X"] - y[j + "X"]),
        }
    write(
        root / "checked_answers.json",
        {"design": DESIGN, "at": reader.now(), "7b": a, "32b": b, "stats": parts},
    )
    print(a, b)
    for k, d in parts.items():
        for t, q in d.items():
            z = q["mean_rule"]
            print(k, t, *[round(x, 4) for x in (z["pp"], *z["ci"], z["p"])])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
