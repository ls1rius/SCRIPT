"""Verify prefix states, batched reference frames, and single-query retrieval hits."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_prefix_delay import (
    HEADER,
    LIMIT,
    PooledKey8,
    inputs,
    read,
    reader,
    write,
)
from script_core.clock_query import nearest, target
from script_core.order_cross import video_interval
from script_core.prefix_probe import rank


def summarize(rows, a):
    keys = [r["key"] for r in rows]
    arms = rows[0][a]["hits"]
    hits = {b: sum(r[a]["hits"][b] for r in rows) for b in arms}
    stats = {}
    for b in arms:
        changes = [int(r[a]["hits"][b]) - int(r[a]["hits"]["solo"]) for r in rows]
        stats[b] = dict(
            gain=changes.count(1),
            loss=changes.count(-1),
            **video_interval(keys, changes),
        )
    return {
        "n": len(rows),
        "hit": hits,
        "paired": stats,
        "stored": sum(r[a]["stored"] for r in rows),
        "changes": sum(r[a]["changed"] for r in rows),
        "delta": max(r[a]["delta"] for r in rows),
    }


def snapshot(path, n):
    x = PooledKey8.restore(path.read_bytes())
    assert x.n == n and x.size <= LIMIT and not x.pending
    frames = {}
    for j, v in x.entries.items():
        t, size = HEADER.unpack_from(v)
        assert t // 1000 == j
        frames[t / 1000] = v[8 : 8 + size]
    assert len(frames) == 192
    return frames


def audit(out):
    reader.clean.verify(out)
    src = Path(read(out / "protocol.json")["src"])
    reader.clean.verify(src)
    p = read(src / "protocol.json")
    orig, gold, anchor = inputs(Path(p["base"]), Path(p["source"]))
    data = read(out / "cases.json")
    assert {
        k: {b: y for b, y in v.items() if b != "options"} for k, v in data.items()
    } == orig
    folder = out / "shards/s0"
    rows = {}
    count = 0
    peak = 0
    for k, case in orig.items():
        rec = read(folder / (k + ".json"))
        assert rec["hashes"] == {f.name: reader.sha(f) for f in (folder / k).iterdir()}
        peak = max(peak, rec["peak"])
        old = src / "shards/s0"
        prev = read(old / (k + ".json"))
        assert prev["hashes"] == {f.name: reader.sha(f) for f in (old / k).iterdir()}
        assert set(rec["rows"]) == set(case["early"])
        for u, record in rec["rows"].items():
            lo, hi = gold[u]["bounds"]
            center = target(case["stems"][u])
            row = {"key": k, "clock": center is not None}
            for a, n in [
                ("E30", case["early"][u]),
                ("L600", case["early"][u] + 570),
                ("end", case["n"]),
            ]:
                value = record[a]
                assert value["n"] == n
                frames = snapshot(folder / k / f"{n}.bin", n)
                times = list(frames)
                if a == "end":
                    assert value["batch"] == anchor[u] == prev["cases"][u]["endpoint"]
                else:
                    assert times == prev["cases"][u][a]["pool"]
                    for arm in ["L600", "S600"] if a == "L600" else [a]:
                        assert record[arm]["batch"] == prev["cases"][u][arm]["chosen"]
                        for t in record[arm]["batch"]:
                            assert (
                                frames[t]
                                == (old / k / f"{round(t * 1000)}.jpg").read_bytes()
                            )
                            count += 1
                sim = np.load(folder / k / f"{u}-{a}.npy", allow_pickle=False)
                selected = rank(times, sim)
                assert value["chosen"] == selected
                selected["batch"] = value["batch"]
                selected["clock_route"] = (
                    nearest(times, center) if center is not None else selected["solo"]
                )
                row[a] = {
                    "stored": any(lo <= t < hi for t in times),
                    "changed": value["batch"] != selected["solo"],
                    "delta": value["max_delta"],
                    "hits": {
                        b: any(lo <= t < hi for t in seq) for b, seq in selected.items()
                    },
                }
            assert u not in rows
            rows[u] = row
    assert len(rows) == len(gold) and count == len(rows) * 48 and peak <= LIMIT
    stats = {}
    for name, c in [("all", None), ("without_clock", False), ("clock", True)]:
        sub = [r for r in rows.values() if c is None or r["clock"] == c]
        if not sub:
            continue
        stats[name] = {}
        for a in ("E30", "L600", "end"):
            s = summarize(sub, a)
            print(name, a, s["n"], s["stored"], s["changes"], s["delta"], s["hit"])
            stats[name][a] = s
    write(
        out / "audit.json",
        {
            "at": reader.now(),
            "complete": True,
            "peak": peak,
            "checked": count,
            "stats": stats,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    audit(p.parse_args().out.resolve())
