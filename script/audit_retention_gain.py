"""Decompose the additional windows kept through the delay under nested capacities."""

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from script.run_online_pilot import read, write
from script_core.evidence_age import CAPS, sites


def attribute(r, k1, k2, delay):
    a, b = [r["trace"][str(k)] for k in (k1, k2)]
    u, v = [x["at_end_of_event"] for x in [a, b]]
    i, j = [
        x["delays"][str(delay)] if delay is not None else x["at_query"] for x in [a, b]
    ]
    assert i <= u <= v and i <= j <= v
    if i:
        return "both"
    if j:
        return "preserved" if u else "new_capture"
    if u:
        return "both_evicted"
    return "new_then_evicted" if v else "both_absent"


def summary(rows, k1, k2, delay):
    keys = sorted({r["key"] for r in rows})
    cats = [
        "both",
        "preserved",
        "new_capture",
        "both_evicted",
        "new_then_evicted",
        "both_absent",
    ]
    table = np.zeros((len(keys), len(cats)), dtype=int)
    same_frame = 0
    for r in rows:
        kind = attribute(r, k1, k2, delay)
        table[keys.index(r["key"]), cats.index(kind)] += 1
        if kind == "preserved":
            lo, hi = r["bounds"]
            last = r["seconds"] if delay is None else hi + delay
            original = {i for i in sites(hi, k1) if lo <= i < hi}
            later = {i for i in sites(last, k2) if lo <= i < hi}
            assert original and later
            same_frame += bool(original & later)
    raw = table.sum(axis=0)
    gain = int(raw[1] + raw[2])
    sample = np.random.default_rng(1213).integers(len(keys), size=(10000, len(keys)))
    total = table[sample].sum(axis=1)
    wins = total[:, 1:3].sum(axis=1)
    ratio = total[wins > 0, 1] / wins[wins > 0]
    return {
        "n": len(rows),
        "videos": len(keys),
        "gain": gain,
        "same_frame": same_frame,
        "different_only": int(raw[1]) - same_frame,
        "classes": dict(zip(cats, raw.tolist())),
        "preserved_fraction": float(raw[1] / gain) if gain else None,
        "preserved_fraction_ci": np.quantile(ratio, [0.025, 0.975]).tolist()
        if len(ratio)
        else None,
    }


def run(path):
    rows = read(path / "storage.json")["rows"]
    assert len(rows) == 1529
    for n in range(1, max(r["seconds"] for r in rows) + 1):
        a, b, c = [set(sites(n, k)) for k in CAPS]
        assert a <= b <= c
    short = [r for r in rows if r["width"] <= 60]
    result = {}
    for d in [None, 1800]:
        retained = [r for r in short if d is None or r["age"] >= d]
        cohorts = {"all": retained}
        for lo, hi in [(1, 5), (6, 15), (16, 30), (31, 60)]:
            cohorts[f"{lo}-{hi}"] = [r for r in retained if lo <= r["width"] <= hi]
        for a, b in itertools.pairwise(CAPS):
            key = f"{a}_to_{b}_" + ("query" if d is None else "after_1800")
            result[key] = {k: summary(v, a, b, d) for k, v in cohorts.items()}
            print(key, result[key]["all"])
    write(path / "gain.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    run(p.parse_args().path)
