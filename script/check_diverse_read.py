"""Independent Schur solves and fixed-strength visual alignment controls."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_mid_ties import inference
from script.run_diverse_read import (
    banks,
    lv_banks,
    lv_labels,
    read,
    reader,
    select,
    write,
)

DESIGN = "bdf638a05eb59e5704d9e058551ae0ca007c6e2887d23140ef43f507517d42a5"


def independent(keys, t):
    x = keys.astype(float)
    G = x @ x.T
    lengths = np.sqrt(G.diagonal())
    V = G / np.outer(lengths, lengths)
    T = np.exp(-abs(np.subtract.outer(t, t)) / (3 * np.median(np.diff(t))))
    return V, T


def solve(K, row, n, expected=None):
    worst = 0.0
    z = (row - row.mean()) / row.std()
    picks = []
    for _ in range(n):
        var = np.ones(len(row))
        if picks:
            a = K[picks, :]
            proj = np.linalg.solve(a[:, picks], a)
            var -= np.sum(a * proj, axis=0)
        scores = z + 4 * np.log(np.maximum(var, 1.0e-14))
        scores[picks] = -np.inf
        if expected is None:
            picks.append(int(np.argmax(scores)))
        else:
            chosen = expected[len(picks)]
            worst = max(worst, float(scores.max() - scores[chosen]))
            assert worst < 1e-11
            picks.append(chosen)
    return picks, worst


def variants(clip, v):
    n = len(v)
    rho = (v.sum() - np.trace(v)) / (n * (n - 1))
    yield np.eye(n)
    yield np.eye(n) * (1 - rho) + rho
    for seed in range(1213, 1245):
        entropy = hashlib.sha256(f"{seed}/{clip}".encode()).digest()
        idx = np.random.default_rng(int.from_bytes(entropy, "big")).permutation(n)
        yield v[np.ix_(idx, idx)]


def verify(stream, source):
    picks = {}
    ties = {}
    for k, uids, keys, t, s in stream:
        v, time = independent(keys, t)

        def kernel(M, time=time):
            return 0.475 * (M + time) + 0.05 * np.eye(len(M))

        K = kernel(v)
        for u, row in zip(uids, s, strict=True):
            p = source[u]
            assert k == p["clip"] and p["times"] == t.tolist()
            actual, _ = solve(K, row, 32)
            desired = p["ranks"]["hybrid"]
            if actual != desired:
                _, worst = solve(K, row, 32, desired)
                ties[u] = {
                    "actual": actual,
                    "saved": desired,
                    "max_conditional_regret": worst,
                    "different16": set(actual[:16]) != set(desired[:16]),
                }
        ctrls = np.stack(
            [select(s, kernel(M), [4])[:, 0, :] for M in variants(k, v)], axis=1
        )
        for u, c in zip(uids, ctrls, strict=True):
            assert u not in picks
            picks[u] = c
    assert set(picks) == set(source)
    return picks, ties


def evaluate(source, picks, labels, ref):
    saved = {r["uid"]: r["ok"] for r in ref["rows"]}
    rows = []
    for u, p in source.items():
        if u not in labels:
            continue
        g = labels[u]
        assert g["clip"] == p["clip"]
        inside = {i for i, t in enumerate(p["times"]) if g["lo"] <= t < g["hi"]}
        hits = [int(bool(inside.intersection(c))) for c in picks[u]]
        own = [
            int(bool(inside.intersection(p["ranks"][m][:16])))
            for m in ("raw", "hybrid")
        ]
        assert own == [saved[u]["raw"], saved[u]["hybrid"]]
        rows.append(
            {"uid": u, "key": g["video"], "targets": len(inside), "ok": own + hits}
        )
    assert len(rows) == len(saved)
    groups = {}
    for name, cond in [
        ("all", lambda x: True),
        ("zero", lambda x: x == 0),
        ("one", lambda x: x == 1),
        ("multi", lambda x: x > 1),
    ]:
        group = [r for r in rows if cond(r["targets"])]
        if not group:
            continue
        hits = np.array([r["ok"] for r in group])
        sums = hits.sum(0)
        groups[name] = {
            "n": len(hits),
            "raw": int(sums[0]),
            "hybrid": int(sums[1]),
            "eye": int(sums[2]),
            "mean": int(sums[3]),
            "permuted": sums[4:].tolist(),
        }
    keys = [r["key"] for r in rows]
    vals = np.array([r["ok"] for r in rows])
    tests = {}
    for tag, v, scale in [
        ("eye", vals[:, 2], 1),
        ("mean", vals[:, 3], 1),
        ("permutation", vals[:, 4:].sum(1), 32),
    ]:
        m = inference(keys, scale * vals[:, 1] - v)
        for f in ("net", "pp", "equal_video_pp"):
            m[f] /= scale
        for f in ("ci", "leave_one_range", "equal_ci"):
            m[f] = [x / scale for x in m[f]]
        tests[tag] = m
    return {"checked": len(source), "groups": groups, "tests": tests, "rows": rows}


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    src = ROOT / spec["source"]
    assert reader.sha(src / "report.json") == spec["sha"]
    config = read(src / "design.json")
    ref = read(src / "report.json")
    assert ref["model"]["weights"]["hybrid"] == 4.0
    val, lv = [ROOT / config[k] for k in ("val", "lv")]
    result = {}
    for name, stream in [("nlq", banks(val, False)), ("lv", lv_banks(lv))]:
        source = read(src / f"{name}_readouts.json")
        picks, ties = verify(stream, source)
        labels = (
            lv_labels(lv)
            if name == "lv"
            else {
                r["id"]: r
                for r in read(
                    ROOT / read(val / "design.json")["input"] / "matches.json"
                )["val"]
            }
        )
        result[name] = evaluate(source, picks, labels, ref[name])
        for u, z in ties.items():
            if u in labels:
                g = labels[u]
                z["hits"] = {
                    a: any(
                        g["lo"] <= source[u]["times"][j] < g["hi"] for j in z[a][:16]
                    )
                    for a in ("actual", "saved")
                }
        result[name]["ties"] = ties
        print(name, result[name]["groups"]["all"], flush=True)
    passed = all(
        m["ci"][0] > 0 and m["p"] < 0.05
        for r in result.values()
        for m in r["tests"].values()
    )
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "design": DESIGN,
            "passed": passed,
            **result,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
