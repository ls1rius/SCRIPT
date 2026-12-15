"""Decompose storage coverage into a time-grid effect and interval alignment residual."""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_asof import inputs, read, write, reader, Mini, ARMS


def chance(t, duration, limit):
    # Uniform continuous start in [0,limit-duration]. Gaps before first and
    # after last contribute like internal gaps. Exact endpoints have measure zero.
    if duration >= limit:
        return 1.0
    if duration <= 0:
        raise ValueError("duration")
    return 1 - np.maximum(0, np.diff(np.r_[0, t, limit]) - duration).sum() / (
        limit - duration
    )


def main(root):
    mini, dense, _ = inputs(root)
    labels = {
        r["uid"]: r["interval"]
        for r in read(ROOT / read(dense / "design.json")["labels"])["rows"]
    }
    report = read(root / "report.json")
    grid = {}
    for v in report["checks"]:
        k = v["key"]
        ts = Mini.restore((mini / "states" / k).read_bytes()).records()["ms"] / 1000
        grid[k] = (ts[-1] + 1, {a: ts[r["sites"]] for a, r in v["arms"].items()})
    rows = []
    for r in report["rows"]:
        lo, hi = labels[r["uid"]]
        limit, views = grid[r["key"]]
        row = dict(uid=r["uid"], duration=hi - lo)
        for a, t in views.items():
            j = t.searchsorted(lo)
            hit = int(j < len(t) and t[j] < hi)
            assert hit == r[a + "_stored"]
            left = t[j - 1] if j else 0.0
            right = t[j] if j < len(t) else limit
            row[a] = dict(
                hit=hit,
                gap=float(right - left),
                expected=float(chance(t, hi - lo, limit)),
            )
        rows.append(row)
    groups = {}
    for key, part in [
        ("all", rows),
        ("short", [r for r in rows if r["duration"] <= 8]),
        ("long", [r for r in rows if r["duration"] > 8]),
    ]:
        stats = {
            a: dict(
                actual=sum(r[a]["hit"] for r in part),
                expected=sum(r[a]["expected"] for r in part),
            )
            for a in ARMS
        }
        for a, b in [("AW", "AT"), ("AT", "AW")]:
            miss = [r for r in part if r[b]["hit"] and not r[a]["hit"]]
            stats[a].update(
                unique_misses=len(miss),
                median_gap=float(np.median([r[a]["gap"] for r in miss])),
                above24=sum(r[a]["gap"] > 24 for r in miss),
                above32=sum(r[a]["gap"] > 32 for r in miss),
            )
        print(key, stats["AW"], stats["AT"])
        groups[key] = stats
    write(
        root / "grid.json",
        dict(
            exploratory=True,
            report=reader.sha(root / "report.json"),
            groups=groups,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
