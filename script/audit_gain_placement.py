"""Hold duration, width and reference age bin fixed, vary only integer placement."""

import argparse
import itertools
import sys
from bisect import bisect_left
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_online_pilot import read, write
from script_core.evidence_age import BINS, CAPS, sites


def recent(limit, delay):
    table = {(k, d): np.zeros(limit + 1, dtype=int) for k in CAPS for d in (0, delay)}
    for t in range(1, limit + 1):
        for k in CAPS:
            s = sites(t, k)
            table[k, 0][t] = s[-1]
            if t > delay:
                end = t - delay
                table[k, delay][end] = s[bisect_left(s, end) - 1]
    return table


def expected(r, a, b, d, table):
    n, w = r["seconds"], r["width"]
    lo, hi = BINS[r["group"]]
    ends = np.arange(max(w, n - hi + 1 if hi is not None else w), n - lo + 1)
    starts = ends - w
    assert len(ends) and ends[0] <= r["bounds"][1] <= ends[-1]
    initial = table[a, 0][ends] >= starts

    def final(k):
        if d is not None:
            assert ends[-1] + d <= n
            return table[k, d][ends] >= starts
        retained = np.array(sites(n, k))
        return retained[np.searchsorted(retained, ends) - 1] >= starts

    x, y = final(a), final(b)
    if d is None:
        for k, z in [(a, x), (b, y)]:
            assert np.isclose(z.mean(), r["trace"][str(k)]["age_matched"])
    assert np.all(x <= y) and np.all(x <= initial)
    return np.array([(y & ~x & initial).mean(), (y & ~x & ~initial).mean()])


def run(path):
    rows = [r for r in read(path / "storage.json")["rows"] if r["width"] <= 60]
    obs = read(path / "gain.json")
    table = recent(max(r["seconds"] for r in rows), 1800)
    out = {}
    for d in (None, 1800):
        for a, b in itertools.pairwise(CAPS):
            key = f"{a}_to_{b}_" + ("query" if d is None else "after_1800")
            data = [r for r in rows if d is None or r["age"] >= d]
            x, y = np.sum([expected(r, a, b, d, table) for r in data], axis=0)
            assert len(data) == obs[key]["all"]["n"]
            out[key] = {
                "expected_preserved": float(x),
                "expected_new_capture": float(y),
                "ratio_of_expectations": float(x / (x + y)),
                "observed_fraction": obs[key]["all"]["preserved_fraction"],
            }
    write(path / "gain_placement.json", out)
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    run(p.parse_args().path)
