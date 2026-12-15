"""Verify physical causality audit and count interval-dependent co-retention effects."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_joint_readers import scale
from script.run_lv_endpoints import (
    ARMS,
    DESIGN,
    Endpoints,
    read,
    reader,
    spread,
    stamp,
    write,
)
from script_core.packet_key8 import Key8


def effect(start, count):
    # Candidate sequence labels 00110011 versus 01010101.
    return int(count == 2 and start % 2 == 0)


def count_hits(times, lo, hi):
    if not lo < hi or not len(times) % 4 == 0:
        raise ValueError("interval or shape")
    indices = [j for j, t in enumerate(times) if lo <= t < hi]
    if indices and indices != list(range(indices[0], indices[-1] + 1)):
        raise ValueError("expected consecutive candidates")
    p = [sum(j // 2 % 2 == coin for j in indices) for coin in (0, 1)]
    s = [sum(j % 2 == coin for j in indices) for coin in (0, 1)]
    c = {"n": len(indices), "blocks": len({j // 4 for j in indices})}
    for t, y in [("P", p), ("S", s)]:
        c[t + "1"] = sum(i >= 1 for i in y)
        c[t + "2"] = sum(i >= 2 for i in y)
        c[t + "cap"] = sum(min(i, 2) for i in y)
    c["trade"] = effect(indices[0] if indices else 0, len(indices))
    assert (
        c["S1"] - c["P1"] == c["P2"] - c["S2"] == c["trade"] and c["Pcap"] == c["Scap"]
    )
    return c


def verify(d, k, meta):
    path = d / (k + ".npz")
    assert reader.sha(path) == meta["trace"]
    with np.load(path) as z:
        t = z["ticks"]
        scores = z["audit"]
    assert len(t) == meta["n"] and (np.diff(t) > 0).all() and np.isfinite(scores).all()
    accepted = [b for b in range((len(t) + 17) // 18) if b in spread(b + 1, 96)]
    expected = [
        18 * b + j
        for b in accepted
        for j in (*range(3, 9), *range(12, 18))
        if 18 * b + j < len(t)
    ]
    assert scores[:, 0].tolist() == expected
    lookup = {int(i): [v, m] for i, v, m in scores}
    selected = {a: [] for a in ("learned", "motion", "center")}
    for block in spread(len(t) // 18, 96):
        for half in (0, 9):
            start = 18 * block + half
            x = np.asarray([lookup[start + i + 3] for i in range(6)])
            for a, offset in zip(selected, [*x.argmax(0), 2], strict=True):
                j = start + offset
                selected[a].extend([int(t[j]), int(t[j + 3])])
    for a in ARMS:
        p = d / (k + "." + a)
        assert reader.sha(p) == meta["arms"][a]["sha"]
        b = Endpoints.restore(p.read_bytes())
        times = [stamp(v) for v in b.entries()]
        ref = [
            v
            for i, v in enumerate(selected["learned"])
            if (i // 2 if a[0] == "P" else i) % 2 == int(a[1])
        ]
        assert times == meta["arms"][a]["times"] == ref
    return {a: [v / 1000 for v in x] for a, x in selected.items()}


def report(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    src = ROOT / cfg["route"]
    idx = ROOT / read(src / "design.json")["index"] / "gpu/shards/s0"
    ann = ROOT / cfg["locations"]
    assert reader.sha(ann) == cfg["sha"]
    bounds = {
        r["uid"]: r["interval"] for r in read(ann)["rows"] if r["interval"] is not None
    }
    plan = read(src / "7b/routes.json")
    meta = read(root / "replay.json")
    assert len(meta) == 83
    rows = []
    for k, v in meta.items():
        times = verify(root / "results", k, v)
        base = Key8.restore((idx / (k + ".key8")).read_bytes())
        assert base.n == v["n"]
        for u, r in plan.items():
            if r["key"] != k or r["clock"] or u not in bounds:
                continue
            lo, hi = bounds[u]
            m = sum(lo <= t < hi for t in base.times())
            rows.append(
                {
                    "uid": u,
                    "key": k,
                    "width": hi - lo,
                    "base": m,
                    **{a: count_hits(ts, lo, hi) for a, ts in times.items()},
                }
            )
    assert len(rows) == 1089 and len({r["uid"] for r in rows}) == 1089
    stats = {}
    for a in ("learned", "motion", "center"):
        records = [r[a] for r in rows]
        s = {
            q: sum(r[q] for r in records) / 2
            for q in ("n", "S1", "P1", "S2", "P2", "Pcap")
        }
        s["trades"] = sum(r["trade"] for r in records)
        s["candidate_counts"] = dict(Counter(str(min(4, r["n"])) for r in records))
        s["trades_by_blocks"] = dict(
            Counter(str(r["blocks"]) for r in records if r["trade"])
        )
        stats[a] = s
    stats["base"] = {
        "n": sum(r["base"] for r in rows),
        "one": sum(r["base"] >= 1 for r in rows),
        "two": sum(r["base"] >= 2 for r in rows),
    }
    stats["comparisons"] = {}
    for a in ("motion", "center"):
        keys = [r["key"] for r in rows]
        delta = np.array([r["learned"]["n"] - r[a]["n"] for r in rows])
        res = scale(keys, delta, 2)
        stats["comparisons"][a] = {
            "mean_count_change": res["pp"] / 100,
            "video_ci": [x / 100 for x in res["ci"]],
            "exact_p": res["p"],
        }
    stats["replay"] = {
        f: sum(v[f] for v in meta.values()) for f in ("n", "checks", "scores")
    }
    write(
        root / "report.json",
        {
            "design": DESIGN,
            "complete": True,
            "at": reader.now(),
            "stats": stats,
            "rows": rows,
        },
    )
    print(stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    report(p.parse_args().out.resolve())
