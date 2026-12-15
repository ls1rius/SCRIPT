"""Sensitivity of temporal hit counts to within-video cyclic donor assignment."""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_equal_scale import read, reader, tables, write
from script_core.capacity_curve import rotate

DESIGN = "410a80af0925c6b6cb5edee6a073f829e6bca77a210bb16934120551827b50f1"
OWN = ["mid", "compact", "matched"]
OTHER = ["donor64", "donor_compact", "rotated"]
PAIRS = {"low_vs_64": (1, 0), "high_vs_64": (2, 0), "low_vs_high": (1, 2)}


def distribution(groups):
    """Integer counts avoid underflow. Joint shift within a video, independent across videos."""
    counts = Counter({0: 1})
    actual = 0
    for shifts in groups:
        if not len(shifts):
            raise ValueError("no donor")
        actual += int(shifts[0])
        freq = Counter(map(int, shifts))
        new = Counter()
        for val, n in counts.items():
            for k, m in freq.items():
                new[val + k] += n * m
        counts = new
    mass = sum(counts.values())
    cut = []
    running = 0
    for v, n in sorted(counts.items()):
        running += n
        for edge in [1, 39][len(cut) :]:
            if running * 40 >= edge * mass:
                cut.append(v)
    return {
        "observed": actual,
        "mean": sum(v * n for v, n in counts.items()) / mass,
        "central95": cut,
        "below": sum(n for v, n in counts.items() if v < actual) / mass,
        "through": sum(n for v, n in counts.items() if v <= actual) / mass,
        "assignments": mass,
        "hist": dict(sorted(counts.items())),
    }


def shifts(times, bounds):
    n = len(bounds)
    t = np.asarray(times)
    if n < 2 or t.shape != (n, 3, 16):
        raise ValueError("invalid video")
    lo, hi = np.asarray([z or [0, 0] for z in bounds]).T
    hits = (
        (lo[:, None, None, None] <= t[None]) & (t[None] < hi[:, None, None, None])
    ).any(axis=-1)
    ids = np.arange(n)
    return hits[ids, (ids + ids[:, None]) % n].astype(int)


def change(before, after, valid):
    if not valid:
        return "missing"
    return ("neither", "gain", "loss", "both")[int(before) * 2 + int(after)]


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    d = ROOT / spec["source"]
    assert read(d / "audit_progress.json")["complete"]
    qas = {}
    for mode, sha in spec["sha"].items():
        f = d / (mode + "_report.json")
        assert reader.sha(f) == sha
        qas[mode] = {r["uid"]: r for r in read(f)["rows"]}
    f = ROOT / spec["labels"]
    assert reader.sha(f) == spec["labels_sha"]
    ann = {r["uid"]: r for r in read(f)["rows"]}
    by = defaultdict(dict)
    for mode, jobs in tables(d).values():
        if mode == "7b":
            for uid, gold, z, _ in jobs:
                key = ann[uid]["key"]
                assert all(
                    q[uid]["key"] == key and gold == q[uid]["gold"]
                    for q in qas.values()
                )
                by[key][uid] = z
    assert len(by) == 83 and sum(map(len, by.values())) == 1274
    parts = []
    detail = {k: {tag: defaultdict(Counter) for tag in ["own", "donor"]} for k in PAIRS}
    n = 0
    for key, items in by.items():
        order = list(rotate(key, items))
        bounds = [ann[u]["interval"] for u in order]
        n += sum(map(bool, bounds))
        a = shifts([[items[u][j] for j in OWN] for u in order], bounds)
        parts.append(a.sum(axis=1))
        for i, u in enumerate(order):
            for p, r in zip(OWN, OTHER, strict=True):
                assert items[u][r] == items[order[(i + 1) % len(order)]][p]
            if bounds[i]:
                assert a[:2, i, ::2].ravel().tolist() == [
                    ann[u]["hits"][k] for k in ["k64", "k192", "rotated64", "rotated"]
                ]
            for s, (v, w) in PAIRS.items():
                for h, (tag, names) in enumerate([("own", OWN), ("donor", OTHER)]):
                    cat = change(a[h, i, w], a[h, i, v], bounds[i])
                    z = detail[s][tag][cat]
                    z["n"] += 1
                    for mode, q in qas.items():
                        for field in ("ok", "fp"):
                            y = q[u][field]
                            z[mode + "_" + field] += y[names[v]] - y[names[w]]
    assert n == 1262
    stats = {
        name: distribution([x[1:, i] for x in parts]) for i, name in enumerate(OTHER)
    }
    for label, (v, w) in PAIRS.items():
        stats[label] = distribution([x[1:, v] - x[1:, w] for x in parts])
        for tag, names in [("own", OWN), ("donor", OTHER)]:
            tab = detail[label][tag]
            assert sum(t["n"] for t in tab.values()) == 1274
            for mode, q in qas.items():
                for field in ["ok", "fp"]:
                    assert sum(t[mode + "_" + field] for t in tab.values()) == sum(
                        row[field][names[v]] - row[field][names[w]]
                        for row in q.values()
                    )
    own = dict(zip(OWN, np.sum([x[0] for x in parts], axis=0).tolist(), strict=True))
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "design": DESIGN,
            "complete": True,
            "own": own,
            "stats": stats,
            "detail": detail,
        },
    )
    print(own)
    for tag, x in stats.items():
        print(
            tag, *(x[k] for k in ("observed", "mean", "central95", "below", "through"))
        )
    print(detail["low_vs_64"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out.resolve())
