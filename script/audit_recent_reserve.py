"""Offline exact candidate availability for causal FIFO plus a dispersed prefix."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_prefix_delay import read, reader, spread, write
from script_core.order_cross import video_interval
from script_core.packet_key8 import Key8

BUDGETS = (0, 16, 32, 64, 128, 192)


def grid(n, w):
    if not 0 <= w <= 192 or n < 0:
        raise ValueError("invalid reserve")
    boundary = max(0, n - w)
    old = spread(boundary, 192 - w) if w < 192 else []
    return old + list(range(boundary, n))


def lifetimes(n, w):
    last = np.arange(n)
    prev = set()
    writes = [0]
    for count in range(1, n + 1):
        cur = set(grid(count, w))
        assert len(cur) == min(count, 192) and cur - prev <= {count - 1}
        writes.append(writes[-1] + len(cur - prev))
        for j in prev - cur:
            last[j] = count - 1
        prev = cur
    for j in prev:
        last[j] = n
    return last, writes


def analyze(src, out):
    reader.clean.verify(src)
    bank = Path(read(src / "protocol.json")["key8"])
    gold = {}
    for p in bank.glob("part-*"):
        reader.clean.verify(p)
        gold.update(read(Path(read(p / "protocol.json")["old"]) / "evaluation.json"))
    queries = read(src / "queries.json")
    lengths = {
        k: Key8.restore((src / "data" / (k + ".key8")).read_bytes()).n for k in queries
    }
    rows = []
    for k, qs in queries.items():
        for u in qs:
            assert k == gold[u]["video"]
            n = lengths[k]
            window = gold[u]["bounds"]
            if window and window[1] <= n and 1 <= window[1] - window[0] <= 60:
                a, b = window
                assert 0 <= a < b <= n and int(a) == a and int(b) == b
                rows.append((k, u, int(a), int(b), n))
    assert len(queries) == 83 and len(rows) == 900
    nmax = max(lengths.values())
    harmonic = np.r_[0, np.cumsum(1.0 / np.arange(1, nmax + 2))]
    summaries = {}
    records = {}
    for w in BUDGETS:
        last, writes = lifetimes(nmax, w)
        steps = np.array(
            [max(0, min(int(max(last[a:b])), n) - b + 1) for _, _, a, b, n in rows]
        )
        horizons = np.array([n - b + 1 for _, _, a, b, n in rows])
        values = {
            "end": (steps == horizons).astype(float),
            "uniform": steps / horizons,
            "harmonic": harmonic[steps] / harmonic[horizons],
        }
        stats = {"writes": sum(writes[n] for n in lengths.values())}
        for delay in (0, 30, 60, 120, 300, 600, 1200):
            valid = horizons > delay
            stats[str(delay)] = [int((steps[valid] > delay).sum()), int(valid.sum())]
        if w == 0:
            base = values
        for key, v in values.items():
            d = video_interval([k for k, *_ in rows], v - base[key])
            stats[key] = {
                "fraction": float(v.mean()),
                "delta": d["mean"],
                "ci": d["ci"],
            }
        summaries[str(w)] = stats
        records[str(w)] = {u: int(t) for (_, u, *_), t in zip(rows, steps)}
        print(
            w,
            stats["writes"],
            [stats[str(i)][0] for i in (0, 30, 60, 120, 300, 600, 1200)],
            [round(stats[k]["fraction"], 4) for k in ("uniform", "harmonic", "end")],
        )
    out.mkdir()
    write(
        out / "report.json",
        {
            "at": reader.now(),
            "source": str(src),
            "lengths": lengths,
            "rows": rows,
            "summary": summaries,
            "steps": records,
            "sha": reader.sha(Path(__file__)),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--src", type=Path, required=True)
    a = p.parse_args()
    analyze(a.src.resolve(), a.out.resolve())
