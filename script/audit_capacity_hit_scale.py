"""Paired answer gains in two readers, grouped by both lists' actual interval hits."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_capacity_scale import collect, read, reader, write
from script_core.order_cross import video_interval

DESIGN = "5afd2966a360e9edcea79008313427329d8ea236f33c5c9eb842329352f9bf15"


def changes(rows, other):
    out = {"n": len(rows)}
    ds = {}
    for size, suffix in [("7", "_7"), ("32", ""), ("32fp", "_fp")]:
        d = np.array(
            [
                int(r["ok"]["matched" + suffix]) - int(r["ok"][other + suffix])
                for r in rows
            ],
            dtype=int,
        )
        ds[size] = d
        stats = video_interval([r["key"] for r in rows], 100 * d)
        out[size] = {
            "net": int(d.sum()),
            "gain": int((d == 1).sum()),
            "loss": int((d == -1).sum()),
            "ci_pp": stats["ci"],
        }
    a, b = ds["7"], ds["32"]
    out["both_gain"] = int(((a == 1) & (b == 1)).sum())
    out["both_lose"] = int(((a == -1) & (b == -1)).sum())
    out["only_7_gain"] = int(((a == 1) & (b != 1)).sum())
    out["only_32_gain"] = int(((b == 1) & (a != 1)).sum())
    out["opposite"] = int((a * b == -1).sum())
    out["interaction"] = int((b - a).sum())
    return out


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    d = read(src / "report.json")
    assert d["complete"]
    locations = {r["uid"]: r for r in read(ROOT / cfg["labels"])["rows"]}
    data, _ = collect(src)
    rows = d["rows"]
    for r in rows:
        u = r["uid"]
        key = r["key"]
        b = locations[u]["interval"]
        assert locations[u]["key"] == key
        views = data[key][u]["views"]
        r["hit"] = (
            {m: int(any(b[0] <= t < b[1] for t in times)) for m, times in views.items()}
            if b
            else None
        )
        if b:
            assert r["hit"]["middle_rev"] == r["hit"]["matched"]
    assert (
        len({r["uid"] for r in rows}) == 1274 and sum(not r["hit"] for r in rows) == 12
    )
    stats = {}
    for m in ["small", "rotated"]:
        sets = {"all": rows}
        for r in rows:
            h = r["hit"]
            label = str(h["matched"]) + str(h[m]) if h else "missing"
            sets.setdefault(label, []).append(r)
        stats[m] = {k: changes(v, m) for k, v in sets.items()}
        for k, v in stats[m].items():
            print(
                m,
                k,
                v["n"],
                v["7"]["net"],
                v["32"]["net"],
                v["32fp"]["net"],
                v["both_gain"],
                v["opposite"],
            )
        for model in ["7", "32", "32fp"]:
            assert stats[m]["all"][model]["net"] == sum(
                v[model]["net"] for k, v in stats[m].items() if k != "all"
            )
    write(
        root / "report.json",
        {
            "complete": True,
            "at": reader.now(),
            "design": DESIGN,
            "stats": stats,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
