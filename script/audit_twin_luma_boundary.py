"""Offline only. Check interval sensitivity and synchronous twin separation."""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_luma_write_qa import (
    ARMS,
    inputs,
    reader,
    read,
    write,
    path_for,
    Point,
    Signal,
)
from script.run_twin_edge import Ledger


def margin(intervals, ts):
    # Positive when a symmetric expansion is needed to hit all intervals.
    return max(min(max(lo - t, t - hi) for t in ts) for lo, hi in intervals)


def run(root):
    _, lu, _, src, meta = inputs(root)
    d = root / "7b"
    reader.clean.verify(d)
    cases = read(d / "cases.json")
    data = read(root / "records.json")
    assert reader.sha(root / "records.json") == read(root / "sealed.json")["records"]
    base = src / "gpu/shards/s0"
    hashes = read(base / "hashes.json")
    audit = read(root / "audit.json")["groups"]
    rows = []
    for u, q in meta.items():
        iv = q["evidence_intervals"]
        if not iv:
            continue
        gaps = None
        if q["task"] == "HSR" and iv["A"] == iv["B"]:
            logs = []
            for b in "AB":
                k = u + "_" + b
                f = base / (k + ".bin")
                assert reader.sha(f) == hashes[k]
                logs.append(Ledger(f.read_bytes()))
            x, y = logs
            assert x.n == y.n
            gaps = []
            for i in range(x.n):
                _, tx, _, _, a = x.at(i)
                _, ty, _, _, z = y.at(i)
                assert tx == ty == i / 4
                gaps.append(
                    (int.from_bytes(a, "big") ^ int.from_bytes(z, "big")).bit_count()
                )
        for b in "AB":
            k = u + "_" + b
            c = cases[k]
            times = {a: [c["times"][j] for j in c["arms"][a]] for a in ARMS}
            for a in "PDF":
                cls = Signal if a == "P" else Point
                stored = cls.restore(path_for(root, lu, k, a, data).read_bytes()).read()
                times[a] = [r[1] for r, _ in stored]
                for m in "LU":
                    assert set(times[a + m]) <= set(times[a])
            for suffix in ("", "L", "U"):
                assert all(
                    t + 0.25 == s
                    for t, s in zip(
                        times["P" + suffix], times["D" + suffix], strict=True
                    )
                )
            row = dict(
                k=k,
                task=q["task"],
                distance={a: margin(iv[b], ts) for a, ts in times.items()},
            )
            if gaps is not None:
                row["max_bits"] = {
                    a: max(gaps[round(t * 4)] for t in ts) for a, ts in times.items()
                }
                row["all_max"] = max(gaps)
            rows.append(row)
    results = {}
    for task in ("HSR", "EOR"):
        group = [r for r in rows if r["task"] == task]
        results[task] = {}
        for a in list("PDF") + ARMS:
            dist = np.array([r["distance"][a] for r in group])
            counts = [int((dist <= x).sum()) for x in [0, 0.125, 0.25]]
            if a in ARMS:
                assert counts[0] == audit[task][a]["hit"]
            results[task][a] = counts
        print(task, results[task])
    aligned = [r for r in rows if "max_bits" in r]
    assert len(aligned) == 108
    metrics = {}
    for a in list("PDF") + ARMS:
        z = np.array([r["max_bits"][a] for r in aligned])
        metrics[a] = dict(
            mean=float(z.mean()),
            median=float(np.median(z)),
            at_max=int(sum(r["all_max"] == r["max_bits"][a] for r in aligned)),
        )
    print(metrics)
    write(
        root / "boundary.json",
        dict(
            audit=reader.sha(root / "audit.json"),
            tolerance=[0, 0.125, 0.25],
            counts=results,
            sync=metrics,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
