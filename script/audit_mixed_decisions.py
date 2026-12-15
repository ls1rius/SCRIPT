"""Compare actual decisions against shuffling whole switch schedules within each video."""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_prefix_delay import read, reader, video_interval, write


def group_stats(switch, gain):
    # All question schedules on the video share the same phase set.
    switches = np.array(switch, dtype=int)
    changes = np.array(gain, dtype=int)
    if switches.ndim != 2 or switches.shape != changes.shape or len(changes) < 1:
        raise ValueError("unmatched schedules")
    if not np.isin(switches, [0, 1]).all() or not np.isin(changes, [-1, 0, 1]).all():
        raise ValueError("invalid switch or outcome")
    observed = int(np.sum(switches * changes))
    expected = float(np.sum(switches.mean(axis=0) * changes.sum(axis=0)))
    return observed, expected


def audit(root):
    obj = read(root / "report.json")
    assert obj["complete"]
    rng = np.random.default_rng(121301)
    grouped = defaultdict(lambda: defaultdict(dict))
    counts = Counter()
    for r in obj["rows"]:
        group = grouped[r["key"]][r["uid"]]
        assert r["phase"] not in group
        gain = r["ok"]["mix"] - r["ok"]["W32"]
        group[r["phase"]] = (r["switch"], gain)
        assert gain * r["switch"] == r["ok"]["adaptive"] - r["ok"]["W32"]
        if r["switch"] and "hits" in r:
            c = str(r["hits"]["W32"]) + str(r["hits"]["adaptive"])
            counts[(c, gain)] += 1
    draws = np.zeros(50000, dtype=int)
    rows = {}
    keys = []
    diffs = []
    for k, questions in sorted(grouped.items()):
        phases = sorted(next(iter(questions.values())))
        ordered = [questions[u] for u in sorted(questions)]
        assert all(sorted(v) == phases for v in ordered)
        arrays = np.array([[v[p] for p in phases] for v in ordered], dtype=int)
        s = arrays[:, :, 0]
        g = arrays[:, :, 1]
        actual, expected = group_stats(s, g)
        rows[k] = {"n": s.size, "observed": actual, "expected": expected}
        keys.extend([k] * s.size)
        diffs.extend([(actual - expected) / s.size] * s.size)
        if np.all(s == s[0]) or np.all(g == g[0]):
            draws += actual
            continue
        for start in range(0, len(draws), 1000):
            idx = rng.permuted(np.tile(np.arange(len(s)), (1000, 1)), axis=1)
            draws[start : start + 1000] += np.sum(s[idx] * g, axis=(1, 2))
    net = sum(v["observed"] for v in rows.values())
    avg = sum(v["expected"] for v in rows.values())
    assert abs(draws.mean() - avg) < 0.15
    paired = video_interval(keys, diffs)
    assert abs(paired["mean"] * len(keys) - (net - avg)) < 1e-8
    result = {
        "at": reader.now(),
        "observed": net,
        "expected": avg,
        "observed_minus_expected": paired,
        "shuffle_quantiles": np.quantile(draws, [0.025, 0.5, 0.975]).tolist(),
        "fraction_ge": float(np.mean(draws >= net)),
        "video": rows,
        "hits": {
            c: {str(d): counts[c, d] for d in [-1, 0, 1]}
            for c in ["00", "01", "10", "11"]
        }
        if counts
        else None,
    }
    write(root / "schedule.json", result)
    print(
        net,
        avg,
        paired["mean"],
        paired["ci"],
        result["shuffle_quantiles"],
        result["fraction_ge"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    audit(p.parse_args().out.resolve())
