"""Frozen ranking diagnostics. Other-question subtraction is offline-only."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_long_memory import bank
from script.audit_rank_dilution import audit
from script.run_online_pilot import read, reader, write
from script_core.capacity_curve import subgrids
from script_core.rank_competition import compare_order, shared_random

CELLS = ("both", "old_only", "large_only", "neither")


def analyze(roots):
    records = audit(roots)
    verified = {r["uid"]: r for r in records["rows"]}
    result = []
    for root in roots:
        labels = read(root / "evaluation.json")
        for key, qs in read(root / "queries.json").items():
            folder = root / "states" / key
            old = subgrids(read(folder / "metadata.json")["samples"])["k64"]
            times = bank(folder / "compressed.bin")
            scores = read(root / "shards/s0" / f"{key}.retrieval.json")
            assert list(qs) == scores["uids"]
            mat = np.asarray(scores["scores"])
            assert len(mat) > 1
            for i, uid in enumerate(qs):
                if uid not in verified:
                    continue
                info = verified[uid]
                lo, hi = labels[uid]["bounds"]
                marked = {j for j, t in enumerate(times) if lo <= t < hi}
                h = len(set(old) & marked)
                baseline = compare_order(mat[i], old, marked)
                assert [baseline["old_rank"], baseline["large_rank"]] == [
                    info["rank"][k] for k in [64, 192]
                ]
                if baseline["class"] == "old_only":
                    baseline["old_time"] = times[baseline["old_target"]]
                others = np.delete(mat, i, axis=0)
                other_counts = Counter(
                    compare_order(v, old, marked)["class"] for v in others
                )
                result.append(
                    {
                        "key": key,
                        "uid": uid,
                        "types": labels[uid]["types"],
                        "bounds": [lo, hi],
                        "cue": info["cue"],
                        "hits_before": h,
                        "hits_added": len(marked) - h,
                        "actual": baseline,
                        "random": shared_random(64, 128, h, len(marked) - h, 16),
                        "other": {k: other_counts[k] / len(others) for k in CELLS},
                        "centered_offline": compare_order(
                            mat[i] - others.mean(axis=0), old, marked
                        ),
                    }
                )
    assert len(verified) == len(result)
    return {
        "at": reader.now(),
        "batches": records["batches"],
        "all": summarize(result),
        "uncued": summarize([r for r in result if not r["cue"]]),
        "rows": result,
    }


def summarize(rows):
    tab = {}
    for arm in ["actual", "random", "other", "centered_offline"]:
        if arm in ("random", "other"):
            hist = {k: sum(r[arm][k] for r in rows) for k in CELLS}
        else:
            hist = {k: sum(r[arm]["class"] == k for r in rows) for k in CELLS}
        assert abs(sum(hist.values()) - len(rows)) < 1e-6
        tab[arm] = {
            **hist,
            "old": hist["both"] + hist["old_only"],
            "large": hist["both"] + hist["large_only"],
        }
    lost = [r for r in rows if r["actual"]["class"] == "old_only"]

    def hit(r, arm):
        return r[arm]["class"] in ("both", "large_only")

    return {
        "n": len(rows),
        "counts": tab,
        "displaced": {
            "questions": len(lost),
            "videos": len({r["key"] for r in lost}),
            "median_prior_rank": float(
                np.median([r["actual"]["old_rank"] for r in lost])
            )
            if lost
            else None,
            "median_new_rank": float(
                np.median([r["actual"]["large_rank"] for r in lost])
            )
            if lost
            else None,
            "score_tie_at_cutoff": sum(r["actual"]["gap_to_cutoff"] == 0 for r in lost),
            "single_prior_hit": sum(r["hits_before"] == 1 for r in lost),
            "recovered_by_centering": sum(hit(r, "centered_offline") for r in lost),
        },
        "centered_vs_actual": {
            "gains": sum(
                hit(r, "centered_offline") and not hit(r, "actual") for r in rows
            ),
            "losses": sum(
                not hit(r, "centered_offline") and hit(r, "actual") for r in rows
            ),
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--series", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--part", choices=["dev", "test"], required=True)
    args = p.parse_args()
    roots = sorted(x.parent for x in (args.series / "qa").glob("batch-*/report.json"))
    if args.part == "dev":
        roots = roots[:4]
        assert [r.name for r in roots] == [f"batch-{i:03d}" for i in range(1, 5)]
    else:
        assert read(args.series / "long_status.json")["status"] == "complete"
        roots = roots[4:]
        assert sum(read(r / "protocol.json")["questions"] for r in roots) == 1274
    data = analyze(roots)
    write(args.out, data)
    print(data["all"])
