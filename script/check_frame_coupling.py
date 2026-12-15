"""Independent identity and path cost checks without reading any answer or prediction."""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_coupling import DESIGN as LV
from script.run_lv_coupling import Key8, read, reader, write
from script.run_twin_coupling import DESIGN as TWIN
from script_core.online_retention import spread


def verify(images, grid, times, views):
    n = len(grid) // 2
    assert (
        len(images) == len(times) == 2 * n
        and len(grid) == 2 * n
        and sorted(set(times)) == list(times)
    )
    assert set(views) == {"C0", "C1", "D0", "D1"}
    # Sum along width, then height. Recompute integer path costs directly.
    x = np.add.reduceat(images, np.arange(0, 336, 14), axis=2, dtype=np.int64)
    x = np.add.reduceat(x, np.arange(0, 196, 14), axis=1, dtype=np.int64).reshape(
        2 * n, -1
    )
    levels = defaultdict(list)
    for j in range(n - 1):
        v = grid[2 * j : 2 * j + 4]
        a, b, c, d = x[2 * j : 2 * j + 4]
        same = int(((a - c) ** 2 + (b - d) ** 2).sum())
        swap = int(((a - d) ** 2 + (b - c) ** 2).sum())
        levels[tuple(np.diff(v))].append((same, swap))
    out = {}
    for t in "CD":
        l, r = views[t + "0"], views[t + "1"]
        assert len(l) == len(r) == n and l[0] == 0
        assert all({l[i], r[i]} == {2 * i, 2 * i + 1} for i in range(n))
        swaps = Counter(
            tuple(np.diff(grid[2 * j : 2 * j + 4]))
            for j in range(n - 1)
            if l[j] % 2 != l[j + 1] % 2
        )
        assert all(swaps[g] == len(values) // 2 for g, values in levels.items())
        value = sum(int((np.diff(x[sel], axis=0) ** 2).sum()) for sel in (l, r))
        goal = 0
        for edges in levels.values():
            goal += sum(u for u, v in edges)
            goal += sum(
                sorted([v - u for u, v in edges], reverse=t == "D")[: len(edges) // 2]
            )
        assert value == goal
        out[t] = value
        out[t + "grid"] = sorted(
            int(v) for sel in (l, r) for v in np.diff(np.asarray(grid)[sel])
        )
        out[t + "pts"] = [
            float(v) for sel in (l, r) for v in np.diff(np.asarray(times)[sel])
        ]
    assert out.pop("Cgrid") == out.pop("Dgrid")
    assert abs(sum(out["Cpts"]) - sum(out["Dpts"])) < 1e-6
    assert out["D"] >= out["C"]
    out["active"] = views["C0"] != views["D0"]
    return out


def summarize(rows):
    v = list(rows.values())
    summary = {
        "n": len(v),
        "active": sum(r["active"] for r in v),
        "strict": sum(r["D"] > r["C"] for r in v),
    }
    for a in "CD":
        x = np.array([r[a + "pts"] for r in v])
        summary[a] = {
            "sum_cost": sum(r[a] for r in v),
            "mean_gap": float(x.mean()),
            "median_gap": float(np.median(x)),
            "p95_gap": float(np.quantile(x, 0.95)),
            "mean_max_gap": float(x.reshape(2 * len(v), -1).max(1).mean()),
        }
    return summary


def check(root):
    d = root / "7b"
    reader.clean.verify(d)
    rows = {}
    h = reader.sha(root / "design.json")
    assert h == reader.sha(d / "design.json")
    if h == TWIN:
        cases = read(d / "cases.json")
        for u, r in cases.items():
            assert (
                r["ordinals"] == spread(r["n"], 16)
                and r["clock"] == r["arms"]
                and set(r["untimed"]) == set(r["arms"])
            )
            a = np.load(d / "frames" / (u + ".npy"), allow_pickle=False)
            rows[u] = verify(a, r["ordinals"], r["times"], r["arms"])
        assert len(rows) == 700
    elif h == LV:
        plans = read(d / "candidates.json")
        for k, g in read(d / "queries.json").items():
            b = Key8.restore((d / "banks" / k).read_bytes())
            pix = {t: np.asarray(b.image(i)) for i, t in enumerate(b.times())}
            for u, q in g.items():
                if u == "anchor":
                    continue
                ts = plans[u]["short"]
                assert k == "index_" + plans[u]["key"]
                views = {m: [ts.index(t) for t in seq] for m, seq in q["views"].items()}
                rows[u] = verify(
                    np.stack([pix[t] for t in ts]), list(range(32)), ts, views
                )
        assert len(rows) == 1096
    else:
        raise ValueError("unknown protocol")
    summary = summarize(rows)
    write(
        root / "audit.json",
        {
            "design": h,
            "manifest": reader.sha(d / "frozen_hashes.json"),
            "summary": summary,
            "rows": rows,
        },
    )
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    check(p.parse_args().out.resolve())
