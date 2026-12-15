"""Check source traces against physical limits and aggregate completed transfer groups."""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_overflow_transfer import (
    BUDGET,
    DESIGN,
    check_raw,
    read,
    reader,
    spec,
    spread,
    write,
)
from script_core.twin_pool import YUV


def verify_row(r):
    n = r["n"]
    assert n >= 16 and 0 < r["peak"] <= BUDGET and r["peak"] <= r["raw_peak"]
    assert bool(r["events"]) == (r["raw_peak"] > BUDGET) == (r["over"] > 0)
    assert 0 <= r["over"] <= n and 8 <= r["admitted"] <= n
    assert all(
        0 <= j < t <= n and old > 0 and (new > 0 or new == -YUV)
        for t, j, old, new in r["events"]
    )
    assert r["yuv"] == sum(z < 0 for _, _, _, z in r["events"])
    assert r["webp"] == sum(0 < z < old for _, _, old, z in r["events"])
    assert [p["n"] for p in r["probes"]] == sorted(
        {1 << k for k in range(4, n.bit_length())} | {n}
    )
    for p in r["probes"]:
        assert p["ordinals"] == spread(p["n"], 16)[:8] and len(p["errors"]) == 8
        assert all(0 <= v <= 255 * 336 * 196 * 3 for v in p["errors"])
        if any(p["errors"]):
            assert any(
                t <= p["n"] and z < 0 and j in p["ordinals"]
                for t, j, _, z in r["events"]
            )
    final = r["probes"][-1]
    assert r["changed"] == sum(x > 0 for x in final["errors"])
    assert (r["ref_sha"] == final["sha"]) == (r["changed"] == 0)
    assert len(r["times"]) == 8 and sorted(set(r["times"])) == r["times"]


def aggregate(rows):
    out = {"streams": len(rows), "n": sum(v["n"] for v in rows)}
    for k in ("raw_peak", "peak"):
        out[k] = max(v[k] for v in rows)
    for k in ("webp", "admitted", "yuv", "changed", "over"):
        out[k] = sum(v[k] for v in rows)
    out.update(
        raw_fit=sum(v["raw_peak"] <= BUDGET for v in rows),
        all_exact=sum(v["yuv"] == 0 for v in rows),
        end_exact=sum(v["changed"] == 0 for v in rows),
        recovered=sum(v["yuv"] > 0 and v["changed"] == 0 for v in rows),
        probes=sum(len(v["probes"]) for v in rows),
        probes_changed=sum(any(p["errors"]) for v in rows for p in v["probes"]),
        webp_attempts=sum(z > 0 for v in rows for _, _, _, z in v["events"]),
        max_end_mae=max(
            sum(v["probes"][-1]["errors"]) / (8 * 336 * 196 * 3) for v in rows
        ),
    )
    assert out["raw_fit"] <= out["all_exact"] <= out["end_exact"]
    return out


def check(root, hist, group, items):
    tag = read(root / (group + "_done.json"))
    assert tag["design"] == DESIGN and tag["complete"] and tag["keys"] == sorted(items)
    rows = []
    for k, (_, record) in items.items():
        r = read(root / group / (k + ".json"))
        assert (
            r["sha"] == record["sha"]
            and r["design"] == DESIGN
            and r["tag"] == group
            and r["key"] == k
            and r["n"] == record["n"]
        )
        verify_row(r)
        if group != "ego":
            check_raw(hist, k, r)
        rows.append(r)
    return rows


def run(root, watch):
    hist, groups = spec(root)
    ready = {}
    while True:
        for tag, items in groups.items():
            if tag in ready or not (root / (tag + "_done.json")).is_file():
                continue
            rows = check(root, hist, tag, items)
            ready[tag] = rows
            print(tag, aggregate(rows), flush=True)
            write(
                root / (tag + "_report.json"),
                {
                    "at": reader.now(),
                    "design": DESIGN,
                    "complete": True,
                    "stats": aggregate(rows),
                },
            )
        if len(ready) == len(groups):
            lv = [v for tag, rows in ready.items() if tag != "ego" for v in rows]
            assert len(lv) == 40 and len(ready["ego"]) == 101
            write(
                root / "report.json",
                {
                    "at": reader.now(),
                    "design": DESIGN,
                    "complete": True,
                    "lv": aggregate(lv),
                    "ego": aggregate(ready["ego"]),
                },
            )
            return
        if not watch:
            raise RuntimeError("not complete")
        time.sleep(15)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    run(a.out.resolve(), a.watch)
