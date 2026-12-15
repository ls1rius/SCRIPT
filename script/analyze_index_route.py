"""Separate missing slots from read misses after conditioning on the query time."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_index_route import DESIGN, read, reader, scale, write
from script_core.clock_query import target
from script_core.packet_key8 import Key8


def covers(center, coarse, fine):
    """All intervals containing center hit by coarse must also hit fine."""
    for x in coarse:
        if not any(min(center, x) <= y <= max(center, x) for y in fine):
            return False
    return True


def measure(rows):
    keys = np.array([z["key"] for z in rows])
    result = {"videos": len(set(keys)), "n": len(rows)}
    for a, b in ("KH", "SH", "KS"):
        y = {m: np.array([r[a + m] - r[b + m] for r in rows]) for m in "NFBX"}
        result[a + b] = {
            "gains": int(sum(y["N"] > 0)),
            "losses": int(sum(y["N"] < 0)),
            "own": scale(keys, y["N"], 1),
            "interaction": scale(keys, 2 * y["N"] - y["F"] - y["B"], 2),
            "before": scale(keys, y["X"], 1),
        }
    return result


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    idx = ROOT / cfg["index"] / "gpu/shards/s0"
    h = ROOT / read(ROOT / cfg["eq"] / "design.json")["standalone"] / "shards/s0"
    rows = read(root / "verified.json")["rows"]
    cases = read(root / "7b/routes.json")
    ann = ROOT / "workdirs/online-cell-capacity-20261213-r1/locations.json"
    assert (
        reader.sha(ann)
        == "d227ab1da88c41138ccbd75bba82d706e84bab879f145f996f51fb1a95bd068d"
    )
    intervals = {v["uid"]: v["interval"] for v in read(ann)["rows"]}
    memory = {}
    for row in rows:
        k, u = row["key"], row["uid"]
        q = cases[u]
        if k not in memory:
            thin = read(h / (k + ".json"))["times"]
            dense = Key8.restore((idx / (k + ".key8")).read_bytes()).times()
            assert set(thin) <= set(dense)
            memory[k] = {"H": thin, "S": dense, "K": dense}
        lo, hi = intervals[u]
        for t, ts in memory[k].items():
            row[t + "available"] = int(any(lo <= x < hi for x in ts))
            assert row[t + "available"] >= row[t + "N"]
        if row["clock"]:
            c = target(q["prompt"].split("(A)")[0])
            v = q["routed"]
            assert v["S"] == v["K"]
            row["inside"] = lo <= c < hi
            row["dominates"] = covers(c, v["H"], v["K"])
            row["complete"] = covers(c, memory[k]["K"], v["K"])
            if row["inside"] and row["dominates"]:
                assert row["KN"] >= row["HN"]
            if row["inside"] and row["complete"]:
                assert row["KN"] == row["Kavailable"]
    groups = {
        "all": rows,
        "clock": [r for r in rows if r["clock"]],
        "other": [r for r in rows if not r["clock"]],
    }
    stats = {k: measure(s) for k, s in groups.items()}
    for b in (True, False):
        groups[str(b)] = [r for r in groups["clock"] if r["inside"] == b]
    summary = {
        k: {
            t: sum(row.get(t, 0) for row in part)
            for t in (
                "HN",
                "SN",
                "KN",
                "Havailable",
                "Kavailable",
                "dominates",
                "complete",
            )
        }
        | {"n": len(part)}
        for k, part in groups.items()
    }
    write(
        root / "coverage.json",
        {
            "at": reader.now(),
            "source": reader.sha(root / "verified.json"),
            "summary": summary,
            "stats": stats,
        },
    )
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
