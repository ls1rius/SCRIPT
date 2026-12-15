"""Paired fidelity and cross-branch differences induced by bounded re-encoding."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_prefix_bits import BUDGET, DESIGN, MODES, read, reader, spec, write
from script.report_twin_capacity_order import interval


def compare(a, b):
    same = np.array([x["raw"] == y["raw"] for x, y in zip(a, b, strict=True)])
    equal = np.array([x["sha"] == y["sha"] for x, y in zip(a, b, strict=True)])
    assert [(x["i"], x["t"]) for x in a] == [(y["i"], y["t"]) for y in b]
    return {
        "same": int(same.sum()),
        "introduced": int((same & ~equal).sum()),
        "erased": int((~same & equal).sum()),
    }


def report(root):
    s = spec(root)
    done = read(root / "done.json")
    assert done["design"] == DESIGN and len(set(done["uids"])) == 700
    rows = {u: read(root / "rows" / (u + ".json")) for u in done["uids"]}
    stems = {z["uid"]: z["stem"] for z in read(ROOT / s["stems"])["rows"]}
    assert len(stems) == 350 and len(set(stems.values())) == 329
    rgb = read(ROOT / s["replay"] / "report.json")
    diff = {z["pair"]: z["E"]["different"] for z in rgb["pairs"]}
    gain = Counter()
    for u, z in rows.items():
        assert z["uid"] == u and z["design"] == DESIGN and z["n"] == rgb["rows"][u]["n"]
        for f, p in zip(z["fixed"]["frames"], z["pool"]["frames"], strict=True):
            assert (f["raw"], f["i"], f["t"]) == (p["raw"], p["i"], p["t"])
            assert 0 <= p["shift"] <= f["shift"] <= 5
            if p["shift"] == f["shift"]:
                assert p["sha"] == f["sha"]
            gain[f["shift"] - p["shift"]] += 1
    out = {}
    pairs = {u: {} for u in stems}
    for mode in MODES:
        stats = [r[mode] for r in rows.values()]
        assert all(
            r["peak"] <= BUDGET and r["max_live_error"] <= 16 and len(r["frames"]) == 8
            for r in stats
        )
        frames = [x for r in stats for x in r["frames"]]
        assert all(
            0 <= x["mae"] <= x["max"] <= (1 << x["shift"]) // 2
            and (x["sha"] == x["raw"]) == (x["max"] == 0)
            for x in frames
        )
        for u in stems:
            a, b = [rows[u + "_" + branch][mode]["frames"] for branch in "AB"]
            r = compare(a, b)
            assert r["same"] == 8 - diff[u]
            if mode == "fixed":
                assert not r["introduced"]
            r["mae"] = sum(x["mae"] for x in a + b) / 16
            pairs[u][mode] = r
        lines = [z[mode] for z in pairs.values()]
        stats_out = {k: sum(z[k] for z in stats) for k in ("rewrites", "old")}
        stats_out.update(
            {
                k: max(z[k] for z in stats)
                for k in ("worst_shift", "peak", "max_live_error")
            }
        )
        stats_out.update(
            {k: sum(z[k] for z in lines) for k in ("same", "introduced", "erased")}
        )
        stats_out.update(
            mae=float(np.mean([x["mae"] for x in frames])),
            worst=max(x["max"] for x in frames),
            shifts=dict(Counter(x["shift"] for x in frames)),
            exact=sum(x["max"] == 0 for x in frames),
            exact_pairs=sum(x["mae"] == 0 for x in lines),
            new_pairs=sum(x["introduced"] > 0 for x in lines),
            erased_pairs=sum(x["erased"] > 0 for x in lines),
        )
        out[mode] = stats_out
    delta = np.array([z["pool"]["mae"] - z["fixed"]["mae"] for z in pairs.values()])
    out.update(
        gained_bits=dict(gain),
        better=int((delta < 0).sum()),
        worse=int((delta > 0).sum()),
        delta=interval(list(stems.values()), delta),
    )
    assert np.isclose(delta.mean(), out["pool"]["mae"] - out["fixed"]["mae"])
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "design": DESIGN,
            "stats": out,
            "pairs": pairs,
        },
    )
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    report(p.parse_args().out.resolve())
