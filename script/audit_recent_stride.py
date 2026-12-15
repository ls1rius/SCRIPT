"""How much storage coverage can be bought with less frequent admissions?"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_recent_reserve import grid, read, reader, write
from script_core.order_cross import video_interval


def strided(n, w, s):
    if s not in (1, 2, 4, 8, 16) or not 0 <= w <= 192:
        raise ValueError("invalid stride or suffix")
    if n <= 192 * s:
        return grid(n, 0)
    return [j * s for j in grid((n + s - 1) // s, w)]


def lifetime(n, w, s):
    old = set()
    last = np.arange(n)
    written = [0]
    for t in range(1, n + 1):
        cur = set(strided(t, w, s))
        assert len(cur) == min(192, t) and cur - old <= {t - 1}
        written.append(written[-1] + len(cur - old))
        for i in old - cur:
            last[i] = t - 1
        old = cur
    for i in old:
        last[i] = n
    return last, written


def run(base, out):
    src = read(base / "report.json")
    assert src["sha"] == reader.sha(ROOT / "script/audit_recent_reserve.py")
    rows = src["rows"]
    nmax = max(src["lengths"].values())
    harmonic = np.r_[0, np.cumsum(1.0 / np.arange(1, nmax + 2))]
    records = {}
    summaries = {}
    for s, w in [(1, 0)] + [(s, w) for s in (1, 2, 4, 8, 16) for w in (8, 16, 32, 64)]:
        last, written = lifetime(nmax, w, s)
        steps = np.array(
            [max(0, min(n, max(last[a:b])) - b + 1) for _, _, a, b, n in rows]
        )
        horizon = np.array([n - b + 1 for _, _, a, b, n in rows])
        values = {
            "end": (steps == horizon).astype(float),
            "uniform": steps / horizon,
            "harmonic": harmonic[steps] / harmonic[horizon],
        }
        if s == 1 and str(w) in src["steps"]:
            assert list(steps) == [src["steps"][str(w)][u] for _, u, *_ in rows]
        ever = np.array([written[b] > written[a] for _, _, a, b, n in rows])
        assert np.all((steps > 0) <= ever)
        if w == 0:
            baseline = values
        summary = {
            "writes": sum(written[n] for n in src["lengths"].values()),
            "ever": int(ever.sum()),
        }
        for d in (0, 30, 60, 120, 300, 600, 1200):
            summary[str(d)] = [int((steps > d).sum()), int((horizon > d).sum())]
        for k, v in values.items():
            diff = video_interval([r[0] for r in rows], v - baseline[k])
            summary[k] = {
                "fraction": float(v.mean()),
                "delta": diff["mean"],
                "ci": diff["ci"],
            }
        tag = f"s{s}_w{w}"
        summaries[tag] = summary
        records[tag] = steps.tolist()
        print(
            tag,
            summary["writes"],
            summary["ever"],
            [summary[str(d)][0] for d in (0, 30, 120, 600)],
            [round(summary[k]["fraction"], 4) for k in ("uniform", "harmonic", "end")],
        )
    out.mkdir()
    write(
        out / "report.json",
        {
            "at": reader.now(),
            "base": str(base),
            "sha": reader.sha(Path(__file__)),
            "summary": summaries,
            "steps": records,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    run(a.base.resolve(), a.out.resolve())
