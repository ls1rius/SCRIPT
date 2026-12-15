"""Examine the time neighborhoods of annotated intervals absent from both banks."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_mid_origins import ARMS, read, reader, reconstruct, write
from script.report_reference_mask import contrast

DESIGN = "3ad489380ce6486ccf211a912151bd37337be73c81be434bed5bc1805a39a5b0"
RADII = (10, 30, 60, 120)
TERMS = {
    "matched": {"matched": 1, "mid": -1},
    "rotated": {"rotated": 1, "donor64": -1},
    "interaction": {"matched": 1, "mid": -1, "rotated": -1, "donor64": 1},
}


def nearby(interval, views, radius):
    left, right = interval
    if radius < 0 or right <= left or len(views) != 4:
        raise ValueError("invalid time window")
    hit = tuple(any(left - radius <= t < right + radius for t in seq) for seq in views)
    tag = ("neither", "gain", "loss", "both")[2 * int(hit[0]) + int(hit[1])]
    return tag, not any(hit)


def measure(rows):
    if not rows:
        return None
    result = {}
    for m in ("32b", "7b"):
        for variant in ("default", "fp"):
            v = [{"key": r["key"], "ok": r[m][variant]} for r in rows]
            tests = {k: contrast(v, t) for k, t in TERMS.items()}
            assert (
                tests["interaction"]["net"]
                == tests["matched"]["net"] - tests["rotated"]["net"]
            )
            result[m + "_" + variant] = tests
    return result


def analyze(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    src = ROOT / spec["source"]
    cfg = read(src / "design.json")
    mid = ROOT / cfg["mid"]
    scale = ROOT / read(mid / "design.json")["scale"]
    base = reconstruct(src)
    labels = {r["uid"]: r["interval"] for r in read(ROOT / cfg["labels"])["rows"]}
    p = ROOT / spec["ties"]
    assert reader.sha(p) == spec["tie_sha"]
    with np.load(p) as t:
        assert t["uids"].tolist() == [r["uid"] for r in base]
        assert t["keys"].tolist() == [r["key"] for r in base]
        tables = {m: t[m] for m in ("7b", "32b")}
    views = {}
    for i in range(2):
        low = read(mid / f"7b-{i}/queries.json")
        high = read(scale / f"qa-{i}/queries.json")
        for k, group in low.items():
            for uid, q in group.items():
                z = {**q["views"], **high[k][uid]["views"]}
                views[uid] = [z[a] for a in ARMS]
    rows = []
    for j, r in enumerate(base):
        if r["origin"] != "absent":
            continue
        u = r["uid"]
        assert nearby(labels[u], views[u], 0) == ("neither", True)
        item = {
            "uid": u,
            "key": r["key"],
            "radius": {s: nearby(labels[u], views[u], s) for s in RADII},
        }
        for m, t in tables.items():
            item[m] = {
                tag: dict(zip(ARMS, t[j, idx, [1, 2, 3, 4]].tolist(), strict=True))
                for tag, idx in [("default", 0), ("fp", -1)]
            }
        rows.append(item)
    assert len(rows) == 436
    groups = {"all": rows}
    for tag in ("neither", "gain", "loss", "both"):
        groups[tag] = [r for r in rows if r["radius"][30][0] == tag]
    for s in RADII:
        groups[f"outside_{s}"] = [r for r in rows if r["radius"][s][1]]
    stats = {k: measure(v) for k, v in groups.items()}
    for m, net in [("32b", 18), ("7b", -6)]:
        z = m + "_default"
        assert (
            net
            == stats["all"][z]["matched"]["net"]
            == sum(
                stats[k][z]["matched"]["net"]
                for k in ("neither", "gain", "loss", "both")
                if stats[k]
            )
        )
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "design": DESIGN,
            "stats": stats,
            "rows": rows,
        },
    )
    for k, s in stats.items():
        if s:
            print(
                k,
                s["32b_default"]["matched"]["n"],
                [[t["net"] for t in d.values()] for d in s.values()],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    analyze(p.parse_args().out.resolve())
