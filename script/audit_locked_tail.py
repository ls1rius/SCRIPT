"""Keep exactly the recent frames already in a nested anchor, ranking history freely."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_suffix_coverage import banks, certified, contrast, read, reader, write
from script.check_suffix_coverage import independent

DESIGN = "b253aaff555cdbabdbc32c2aca13149100dc140ba3b6e4929d4f32043dea5c75"


def quota(z, w, k):
    order = np.argsort(-np.asarray(z), kind="stable")
    tail = order >= len(z) - w
    if not 0 <= k <= min(16, w) or 16 - k > len(z) - w:
        raise ValueError("infeasible quota")
    return np.sort(np.r_[order[tail][:k], order[~tail][: 16 - k]])


def collect(src, design):
    assert reader.sha(src / "choices.json") == design["sha"]
    choices = read(src / "choices.json")["rows"]
    rows = []
    for r, (meta, t, z, prior) in zip(
        choices, banks(read(src / "design.json")), strict=True
    ):
        assert all(r[k] == v for k, v in meta.items())
        span = r["stop"] * 1000
        w = r["w"]
        edge = span - w * 1000
        assert t[-w] >= edge > t[-w - 1]
        times = r["ticks"]
        recent = {m: [x for x in v if x >= edge] for m, v in times.items()}
        assert recent["coordinate"] == recent["suffix"] == recent["anchor"]
        n = len(recent["anchor"])
        assert len(recent["global"]) <= n
        lock = quota(z, w, n)
        assert [int(x) for x in t[lock] if x >= edge] == recent["anchor"]
        assert z[lock].sum() >= r["score"]["suffix"] - 1e-10
        assert t[quota(z, w, len(recent["global"]))].tolist() == times["global"]
        times["locked"] = t[lock].tolist()
        if w == 32:
            times["eight"] = t[quota(z, w, 8)].tolist()
        rows.append(
            {
                **meta,
                "times": times,
                "recent": n,
                "valid": independent(times["locked"], times["anchor"], span),
                "full": certified(t[lock], times["anchor"], span),
            }
        )
    return rows


def report(root):
    assert reader.sha(root / "design.json") == DESIGN
    design = read(root / "design.json")
    src = ROOT / design["source"]
    rows = collect(src, design)
    labels = {
        r["uid"]: r for r in read(ROOT / read(src / "design.json")["labels"])["rows"]
    }
    for r, o in zip(rows, read(src / "report.json")["rows"], strict=True):
        lo, hi = labels[r["uid"]]["interval"]
        r["phase_name"] = o["phase_name"]
        r["ok"] = {
            m: int(any(lo * 1000 <= x < hi * 1000 for x in v))
            for m, v in r["times"].items()
        }
        assert all(r["ok"][m] == val for m, val in o["ok"].items())
        edge = 1000 * (r["stop"] - r["w"])
        if lo * 1000 >= edge:
            assert r["ok"]["locked"] == r["ok"]["suffix"]
        r["tail_hit"] = any(
            max(edge, lo * 1000) <= x < hi * 1000 for x in r["times"]["locked"]
        )
    stats = {}
    for g in ("jitter", "fixed"):
        for w in (8, 32):
            for phase in ("early", "middle", "late"):
                group = [
                    r
                    for r in rows
                    if (g == "jitter") == (r["group"] == "jitter")
                    and r["w"] == w
                    and r["phase_name"] == phase
                ]
                name = f"{g}_{w}_{phase}"
                totals = {a: sum(r["ok"][a] for r in group) for a in group[0]["ok"]}
                test = contrast(group, {"suffix": 1, "locked": -1})
                stats[name] = {
                    "totals": totals,
                    "test": test,
                    "tail_hits": sum(r["tail_hit"] for r in group),
                    "mean_recent": float(np.mean([r["recent"] for r in group])),
                    "full_violations": sum(not r["full"] for r in group),
                    "violations": sum(not r["valid"] for r in group),
                }
                print(
                    name,
                    list(totals.values()),
                    test["histogram"],
                    np.round(test["ci_pp"], 2),
                    stats[name]["tail_hits"],
                    stats[name]["violations"],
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


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    report(p.parse_args().out)
