"""Timing-only ceiling on skipped frame encodings, independent of byte pressure."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_query_frequency import (
    SPACING,
    read,
    reader,
    schedule,
    schedules,
    write,
)


def ends(n, drops):
    # An arrival at zero-based index i can be read at counts i+1 through last[i].
    last = np.full(n, n, dtype=np.int64)
    for t, old in enumerate(drops[:n]):
        if old is not None:
            assert 0 <= old < t and last[old] == n
            last[old] = t
    return last


def eligible(last, stops):
    n = len(last)
    if n not in stops or min(stops) < 1 or max(stops) > n:
        raise ValueError("need terminal flush")
    events = np.zeros(n + 1, dtype=np.int64)
    events[list(stops)] = 1
    prefix = np.cumsum(events)
    return int((prefix[last] == prefix[:-1]).sum())


def expected(last, gap, first=192):
    n = len(last)
    if gap < 1 or first < 1 or first > n:
        raise ValueError("invalid trigger")
    i = np.arange(n)
    keep = (last < n) & ((last < first) | (i >= first))
    # Frames gone before the first deterministic trigger incur no random hazard.
    return float(
        np.sum(last < first) + np.sum((1 - 1 / gap) ** (last - i)[keep & (i >= first)])
    )


def analyze(root, nvideos):
    obj = read(root / f"frequency-{nvideos}.json")
    base = Path(obj["base"])
    assert read(base / "lengths.json") == obj["hashes"]
    lengths = {}
    for k, h in obj["hashes"].items():
        assert reader.sha(base / (k + ".json")) == h
        lengths[k] = len(read(base / (k + ".json"))["sizes"])
    assert len(lengths) == nvideos and set(lengths) == set(obj["videos"])
    table = {}
    for w in (8, 32):
        drops = schedule(max(lengths.values()), w)
        result = {}
        for index, k in enumerate(sorted(lengths)):
            n = lengths[k]
            last = ends(n, drops)
            assert min((last - np.arange(n))[last < n]) >= w
            for name, stops in schedules(n, index):
                row = result.setdefault(
                    name, {"possible": 0, "actual": 0, "theoretical_mean": 0.0}
                )
                potential = eligible(last, stops)
                val = obj["videos"][k][name][str(w)]["totals"]["skipped"]
                assert 0 <= val <= potential
                row["possible"] += potential
                row["actual"] += val
                if name.startswith("random_"):
                    gap = int(name.split("_")[1])
                    assert gap in SPACING
                    row["theoretical_mean"] += expected(last, gap)
                else:
                    row["theoretical_mean"] += potential
        table[str(w)] = result
        for key in (
            "regular_32",
            "random_32",
            "regular_64",
            "random_64",
            "regular_256",
            "end",
        ):
            print(nvideos, w, key, result[key], flush=True)
    write(
        root / f"ceiling-{nvideos}.json",
        {"at": reader.now(), "lengths": lengths, "table": table},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    for n in (12, 28):
        analyze(args.out.resolve(), n)
