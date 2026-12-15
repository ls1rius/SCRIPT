"""Paired reader differences under early-retention rules, grouped by question stem."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_mid_ties import exact_flip
from script.report_twin_capacity_order import (
    ARMS,
    DESIGN,
    effects,
    interval,
    read,
    reader,
    write,
)

HASH = {
    "7b": "4a6af1f4c8c89155f047bc586c854a1c63666dfd94cea866e3057850c0b61fef",
    "32b": "314dc59122bd465ea8aa859b325c4d63ca0eec7adff581e25f5410d6c24f1b9b",
}


def paired(stems, y):
    x = np.asarray(y, float)
    if x.ndim != 1 or len(stems) != len(x) or len(set(stems)) <= 1:
        raise ValueError("need multiple stems")
    n = np.rint(x * 720).astype(int)
    assert np.allclose(x * 720, n, atol=1e-8, rtol=0)
    _, idx = np.unique(stems, return_inverse=True)
    counts = np.bincount(idx)
    w = np.bincount(idx, weights=n).astype(int)
    divisor = max(1, int(np.gcd.reduce(w)))
    scaled = (w // divisor).tolist()
    return {
        **interval(stems, x),
        "sign_p": exact_flip(scaled),
        "leave_stem_out": [
            float(f((n.sum() - w) / 720 / (len(n) - counts))) for f in (min, max)
        ],
        "positive": int((w > 0).sum()),
        "negative": int((w < 0).sum()),
    }


def study(keys, values):
    table = {}
    for m, x in values.items():
        v = effects(*x)
        v["mean_order"] = (v["approx"] + v["exact"]) / 2
        table[m] = v
    table["32b_minus_7b"] = {k: table["32b"][k] - table["7b"][k] for k in table["7b"]}
    out = {}
    for m, rows in table.items():
        out[m] = {}
        for k, x in rows.items():
            out[m][k] = paired(keys, x)
    return out


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    rows = {}
    for m, sha in HASH.items():
        path = root / (m + "_report.json")
        assert reader.sha(path) == sha
        r = read(path)
        assert r["complete"] and r["design"] == DESIGN
        rows[m] = r["rows"]
    assert len(rows["7b"]) == 350
    for a, b in zip(*rows.values(), strict=True):
        assert all(a[k] == b[k] for k in ("uid", "stem", "group", "sharedA", "sharedB"))
        for row in (a, b):
            for arm in ARMS:
                v = row[arm]
                assert v["assignment"] == (
                    1.0 if v["signed"] > 0.001 else 0.0 if v["signed"] < -0.001 else 0.5
                )
    keys = [z["stem"] for z in rows["7b"]]
    assert len(set(keys)) == 329
    result = {}
    for field in ("common_rule", "assignment", "first"):
        x = {
            m: np.array([[r[a][field] for r in records] for a in ARMS])
            for m, records in rows.items()
        }
        r = study(keys, x)
        for m in rows:
            if field == "common_rule":
                prev = read(root / (m + "_report.json"))["all"]["tests"]
                for k, z in prev.items():
                    assert all(r[m][k][f] == value for f, value in z[field].items())
        result[field] = r
        for m, tests in r.items():
            for k in ("exact", "approx", "mean_order", "interaction", "natural_change"):
                v = tests[k]
                print(
                    field,
                    m,
                    k,
                    *[round(100 * i, 2) for i in (v["mean"], *v["ci975"])],
                    round(v["sign_p"], 6),
                )
    write(
        root / "scale.json",
        {
            "complete": True,
            "at": reader.now(),
            "exploratory": True,
            "sources": HASH,
            "fields": result,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
