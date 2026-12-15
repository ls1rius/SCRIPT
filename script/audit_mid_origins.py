"""Partition nested capacity gains by observed archive and retrieval transitions."""

import argparse
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_long_memory import bank
from script.report_reference_mask import contrast
from script.run_capacity_exchange import DESIGN, read, reader, write
from script.run_mid_capacity import DESIGN as MID
from script_core.capacity_curve import rotate, subgrids
from script_core.clock_query import target

ARMS = ["mid", "matched", "donor64", "rotated"]


def identify(stored, chosen):
    if not (chosen[0] <= stored[0] <= stored[1] and chosen[1] <= stored[1]):
        raise ValueError("impossible retrieval")
    if not stored[1]:
        return "absent"
    if not stored[0]:
        return "new_hit" if chosen[1] else "new_miss"
    return {(1, 1): "kept", (0, 0): "missed", (1, 0): "lost", (0, 1): "found"}[
        tuple(chosen)
    ]


def reconstruct(root):
    cfg = read(root / "design.json")
    assert (
        reader.sha(root / "design.json") == DESIGN
        and reader.sha(ROOT / cfg["labels"]) == cfg["labels_sha"]
    )
    labels = {r["uid"]: r for r in read(ROOT / cfg["labels"])["rows"]}
    mid = ROOT / cfg["mid"]
    assert reader.sha(mid / "design.json") == MID
    start = ROOT / read(mid / "design.json")["scale"]
    rows = []
    for i in range(2):
        large = start / f"qa-{i}"
        small = mid / f"7b-{i}"
        for d in (large, small, mid / f"32b-{i}"):
            reader.clean.verify(d)
        a = read(small / "queries.json")
        assert a == read(mid / f"32b-{i}" / "queries.json")
        b = read(large / "queries.json")
        for k, qs in a.items():
            f = (large / "banks" / k).resolve()
            assert (
                f == (small / "banks" / k).resolve()
                and f == (mid / f"32b-{i}" / "banks" / k).resolve()
            )
            with f.open("rb") as fh:
                count = struct.unpack("<I", fh.read(4))[0]
            grid = bank(f)
            g64 = {grid[j] for j in subgrids(count)["k64"]}
            assert len(grid) == 192 and len(g64) == 64
            others = rotate(k, list(qs))
            for u, q in qs.items():
                z = labels[u]
                assert z["key"] == k and b[k][u]["prompt"] == q["prompt"]
                explicit = target(q["prompt"].split("(A)")[0]) is not None
                assert explicit == z["clock"]
                names = ["k64", "k192", "rotated64", "rotated"]
                x, y = q["views"], b[k][u]["views"]
                assert (
                    x["donor64"] == qs[others[u]]["views"]["mid"]
                    and y["rotated"] == b[k][others[u]]["views"]["matched"]
                )
                lists = [x["mid"], y["matched"], x["donor64"], y["rotated"]]
                assert all(v == sorted(set(v)) and len(v) == 16 for v in lists)
                for lo, hi in [lists[:2], lists[2:]]:
                    assert (
                        set(lo) <= g64
                        and set(hi) <= set(grid)
                        and (set(hi) & g64) <= set(lo)
                    )
                r = {
                    "uid": u,
                    "key": k,
                    "clock": explicit,
                    "shared": len(set(lists[0]) & set(lists[1])),
                    "origin": "missing",
                    "donor": "missing",
                    "short": False,
                }
                if z["interval"]:
                    l, h = z["interval"]

                    def hit(v, l=l, h=h):
                        return int(any(l <= t < h for t in v))

                    stored = [hit(g64), hit(grid)]
                    chosen = list(map(hit, lists))
                    assert all(chosen[j] == z["hits"][m] for j, m in enumerate(names))
                    r.update(
                        origin=identify(stored, chosen[:2]),
                        donor=identify(stored, chosen[2:]),
                        short=1 <= h - l <= 60,
                        stored=stored,
                        hit=chosen,
                    )
                rows.append(r)
    assert (
        len(rows) == len({r["uid"] for r in rows}) == 1274
        and sum(r["clock"] for r in rows) == 178
    )
    assert (
        sum(r["origin"] == "missing" for r in rows) == 12
        and sum(r["short"] for r in rows) == 900
    )
    assert [sum(r["hit"][j] for r in rows if "hit" in r) for j in range(4)] == [
        386,
        465,
        295,
        271,
    ]
    return rows


def describe(rows, a, b):
    delta = contrast(rows, {a: 1, b: -1})
    old = sum(r["ok"][b] for r in rows)
    return {**delta, "before": old, "after": old + delta["net"]}


def summarize(rows):
    summary = {}
    for path, a, b in [("origin", "matched", "mid"), ("donor", "rotated", "donor64")]:
        grouped = defaultdict(list)
        for r in rows:
            grouped[r[path]].append(r)
        total = describe(rows, a, b)
        parts = {k: describe(g, a, b) for k, g in grouped.items()}
        assert sum(v["net"] for v in parts.values()) == total["net"]
        summary[path] = {"all": total, "parts": parts}
    return summary


def analyze(root, mode):
    mid = ROOT / read(root / "design.json")["mid"]
    data = read(mid / f"{mode}_report.json")
    assert data["complete"] and data["design"] == MID
    rows = reconstruct(root)
    for r, q in zip(rows, data["rows"], strict=True):
        assert r["key"] == q["key"] and r["uid"] == q["uid"]
        r["ok"] = {m: q["ok"][m] for m in ARMS}
    groups = {
        "all": rows,
        "clock": [r for r in rows if r["clock"]],
        "no_clock": [r for r in rows if not r["clock"]],
        "short": [r for r in rows if r["short"]],
    }
    stats = {k: summarize(g) for k, g in groups.items()}
    assert stats["all"]["origin"]["all"]["net"] == data["all"]["tests"]["late"]["net"]
    delta = stats["all"]["origin"]["all"]["net"] - stats["all"]["donor"]["all"]["net"]
    assert delta == data["all"]["tests"]["interaction"]["net"]
    write(
        root / (mode + "_origins.json"),
        {"at": reader.now(), "stats": stats, "rows": rows},
    )
    print(mode, Counter(r["origin"] for r in rows), flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--size", choices=["7b", "32b"], required=True)
    a = p.parse_args()
    analyze(a.out.resolve(), a.size)
