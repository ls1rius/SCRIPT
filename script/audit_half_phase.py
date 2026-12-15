"""Integrate the effect of log-grid phase on hits without optimizing it on labels."""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import itertools

from script.audit_half_gap import DESIGN, read, reader, write
from script_core.half_gap import ages

CONTENT = "c166928b51b63c03a1f909868faa97403ca4a811b74f0922735e9bada32f27e0"


def phase_grid(h, r, m, theta):
    # Interior test point. theta=0 is verified separately from exact timestamps.
    k = math.ceil(m * math.log2(h) - theta) - 1
    return [0] + sorted(math.floor(2 ** ((k + theta - d) / m)) for d in ages(k, r, m))


def probability(h, r, m, lo, hi):
    """Independent integral over the age of the latest mark and its parity."""
    lo = max(0, lo)
    hi = min(h, hi)
    if hi <= lo:
        return 0.0
    if lo == 0:
        return 1.0
    x = m * math.log2(h / hi)
    y = m * math.log2(h / lo)
    total = 0.0
    for k in (100, 101):
        # Measure the union in phase space, even when several marks hit.
        end = 0.0
        for d in reversed(ages(k, r, m)):
            right = min(1.0, y - d)
            total += max(0.0, right - max(end, x - d))
            end = max(end, right)
    return total / 2


def sweep(h, r, m, intervals):
    boundaries = {0.0, 2.0, (m * math.log2(h)) % 1}
    boundaries.add(1 + (m * math.log2(h)) % 1)
    # Crossing an integer log exponent switches parity, once per unit.
    for bounds in intervals:
        for t in bounds:
            if t > 0:
                phase = (m * math.log2(t)) % 1
                boundaries.update((phase, phase + 1))
    points = sorted(boundaries)
    result = []
    for a, b in itertools.pairwise(points):
        if b - a < 1e-12:
            continue
        x = phase_grid(h, r, m, (a + b) / 2)
        assert len(set(x)) == r and x[0] == 0 and x[-1] < h
        hits = np.array([any(lo <= t < hi for t in x) for lo, hi in intervals], int)
        result.append((a, b, hits))
    probs = np.array([probability(h, r, m, *pair) for pair in intervals])
    np.testing.assert_allclose(
        sum((b - a) * v / 2 for a, b, v in result), probs, atol=1e-9, rtol=0
    )
    return result


def summary(p):
    p = np.array(p)
    assert p.min() >= 0 and abs(p.sum() - 1) < 1e-9
    p /= p.sum()
    q = np.flatnonzero(p > 0)
    return {
        "mean": float(p @ np.arange(len(p))),
        "range": [int(q[0]), int(q[-1])],
        "central": np.searchsorted(p.cumsum(), [0.025, 0.975]).tolist(),
        "pmf": p.tolist(),
    }


def distribution(per_video):
    independent = np.ones(1)
    events = Counter()
    for segments in per_video:
        block = np.zeros(max(s for a, b, s in segments) + 1)
        for a, b, s in segments:
            block[s] += (b - a) / 2
            events[a] += s
            events[b] -= s
        independent = np.convolve(independent, block)
    joint = np.zeros(len(independent))
    count = 0
    points = sorted(events)
    for a, b in itertools.pairwise(points):
        count += events[a]
        if b - a > 1e-12:
            joint[count] += (b - a) / 2
    a, b = summary(joint), summary(independent)
    assert abs(a["mean"] - b["mean"]) < 1e-7
    return {"shared": a, "independent": b}


def matched(h, positions, qty, lo, hi):
    """Retain ordinal zero, then draw qty-1 other early frames without replacement."""
    assert positions[0] == 0 and 1 <= qty <= len(positions) and max(positions) < h
    if lo <= 0 < hi:
        return 1.0
    n = len(positions) - 1
    hits = sum(lo <= x < hi for x in positions[1:])
    return 1 - math.comb(n - hits, qty - 1) / math.comb(n, qty - 1)


def run(root):
    src = root / "lv.json"
    assert reader.sha(root / "design.json") == DESIGN
    archive = read(src)
    archive.pop("at")
    payload = json.dumps(archive, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(payload).hexdigest() == CONTENT
    rows = defaultdict(list)
    for row in archive["rows"]:
        rows[row["key"]].append(row)
    out = {}
    for r, m in ((8, 3), (16, 6)):
        t = "H" + str(r + m)
        base = "S" + str(r + m)
        totals = {"all": [], "early": []}
        matched_sum = 0
        counts = Counter()
        for k, v in archive["videos"].items():
            h = (v["n"] + 1) // 2
            positions = v["times"][t]
            assert phase_grid(h, r, m, 0) == positions
            qty = sum(i < h for i in v["times"][base])
            counts[qty] += 1
            intervals = [z["interval"] for z in rows[k]]
            early = np.array([z["early"] for z in rows[k]], bool)
            matched_sum += sum(
                matched(h, positions, qty, *z["interval"])
                for z in rows[k]
                if z["early"]
            )
            spans = sweep(h, r, m, intervals)
            for arm, mask in (("all", np.ones(len(early), bool)), ("early", early)):
                totals[arm].append([(a, b, int(w[mask].sum())) for a, b, w in spans])
        res = {a: distribution(v) for a, v in totals.items()}
        res["matched_early"] = matched_sum
        res["early_counts"] = dict(counts)
        out[t] = res
        print(t, counts, matched_sum)
        for arm in totals:
            print(
                arm,
                {k: (v["mean"], v["central"], v["range"]) for k, v in res[arm].items()},
            )
    write(
        root / "phase.json",
        {
            "input_sha": reader.sha(src),
            "content_sha": CONTENT,
            "at": reader.now(),
            "exploratory": True,
            "policies": out,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
