"""Mechanical dilution controls for event hits in a nested candidate set."""

import argparse
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_prefix_delay import classify
from script.run_prefix_delay import inputs, read, reader, write
from script_core.order_cross import video_interval


def uniform(n, positive, k=16):
    if not 0 <= positive <= n or not 0 < k <= n:
        raise ValueError("invalid population")
    return 1 - comb(n - positive, k) / comb(n, k)


def interleave(n, m, r, k=16):
    """Old order fixed, choose its m positions uniformly from n. Rank r is 1-based."""
    if not 1 <= r <= m <= n or not 0 < k <= n:
        raise ValueError("invalid ranking")
    return sum(comb(m, j) * comb(n - m, k - j) for j in range(r, min(k, m) + 1)) / comb(
        n, k
    )


def run(root):
    src = root / "gpu"
    reader.clean.verify(src)
    p = read(src / "protocol.json")
    cases, gold, _ = inputs(Path(p["base"]), Path(p["source"]))
    report = read(src / "report.json")
    assert report["complete"] and cases == read(src / "cases.json")
    rows = {}
    for key, c in cases.items():
        records = read(src / "shards/s0" / (key + ".json"))["cases"]
        for u in c["early"]:
            row = records[u]
            d = classify(row)
            s, l = row["S600"], row["L600"]
            lo, hi = gold[u]["bounds"]

            def relevant(pool, lo=lo, hi=hi):
                return {t for t in pool if lo <= t < hi}

            m = d["survivors"]
            n = len(l["pool"])
            pos = relevant(s["pool"])
            assert pos == relevant(l["pool"]) and n == 192
            keep = set(l["chosen"]) & set(s["pool"])
            assert keep <= set(s["chosen"])
            before = bool(relevant(s["chosen"]))
            after = bool(relevant(l["chosen"]))
            assert not after or before
            assert report["rows"][u]["S600"] == [bool(pos), before] and report["rows"][
                u
            ]["L600"] == [bool(pos), after]
            rows[u] = {
                "video": key,
                "survivors": m,
                "positive": len(pos),
                "S": int(before),
                "L": int(after),
                "uniform_S": uniform(m, len(pos)),
                "uniform_L": uniform(n, len(pos)),
                "old_selected": len(keep),
                "expected_old": 16 * m / n,
            }
    keys = [r["video"] for r in rows.values()]
    totals = {
        k: sum(r[k] for r in rows.values())
        for k in ("S", "L", "uniform_S", "uniform_L", "old_selected", "expected_old")
    }
    delta = video_interval(
        keys, [r["L"] - r["S"] - r["uniform_L"] + r["uniform_S"] for r in rows.values()]
    )
    occupancy = video_interval(
        keys, [(r["old_selected"] - r["expected_old"]) / 16 for r in rows.values()]
    )
    print(totals, delta["mean"], delta["ci"], occupancy["mean"], occupancy["ci"])
    write(
        root / "competition.json",
        {
            "at": reader.now(),
            "totals": totals,
            "excess_hit_delta": delta,
            "old_slot_share_delta": occupancy,
            "rows": rows,
        },
    )


def conditional(out):
    reader.clean.verify(out)
    src = Path(read(out / "protocol.json")["src"])
    rows = read(src.parent / "competition.json")["rows"]
    import numpy as np

    audit = read(out / "audit.json")["rows"]
    p = read(src / "protocol.json")
    cases, gold, _ = inputs(Path(p["base"]), Path(p["source"]))
    assert set(audit) == set(rows) == set(gold)
    results = {}
    for key, c in cases.items():
        folder = out / "shards/s0"
        hashes = read(folder / (key + ".json"))["hashes"]
        records = read(src / "shards/s0" / (key + ".json"))["cases"]
        for u in c["early"]:
            record = records[u]
            pool = record["L600"]["pool"]
            old = set(record["S600"]["pool"])
            path = folder / key / f"{u}-L600.npy"
            assert reader.sha(path) == hashes[path.name]
            solo = np.load(path, allow_pickle=False)[0]
            lo, hi = gold[u]["bounds"]
            order = sorted(pool, key=lambda t: (-solo[pool.index(t)], t))
            shortlist = [t for t in order if t in old]
            ranks = [i + 1 for i, t in enumerate(shortlist) if lo <= t < hi]
            assert (
                len(ranks) == rows[u]["positive"]
                and len(shortlist) == rows[u]["survivors"]
            )
            rank = min(ranks) if ranks else None
            prob = interleave(len(pool), len(old), rank) if rank else 0.0
            after = any(lo <= t < hi for t in order[:16])
            assert after == audit[u]["L600"]["hits"]["solo"]
            results[u] = {
                "video": key,
                "rank": rank,
                "S": int(bool(rank and rank <= 16)),
                "predicted_L": prob,
                "L": int(after),
            }
    totals = {k: sum(r[k] for r in results.values()) for k in ("S", "predicted_L", "L")}
    delta = video_interval(
        [r["video"] for r in results.values()],
        [r["L"] - r["predicted_L"] for r in results.values()],
    )
    print(totals, delta["mean"], delta["ci"])
    write(
        out / "interleave.json",
        {"at": reader.now(), "totals": totals, "deviation": delta, "rows": results},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--conditional", action="store_true")
    a = p.parse_args()
    (conditional if a.conditional else run)(a.out.resolve())
