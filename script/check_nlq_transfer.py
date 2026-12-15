"""Recompute slot ranks, all other-query controls and where localization failed."""

import argparse
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_recent_replica import exact
from script.read_prefix_delay import video_interval
from script.run_nlq_transfer import read, reader, write
from script_core.online_retention import spread


def compare(scores, times, bounds):
    """Return the full per-clip matrix of target rows by query columns."""
    raw = np.asarray(scores)
    ts = np.asarray(times, dtype=np.float64) / 3
    order = np.argsort(-raw, axis=1, kind="stable")
    windows = np.asarray(bounds)
    assert raw.shape == (len(windows), 192) and windows.shape == (len(raw), 2)
    valid = (windows[:, 0, None] <= ts) & (ts < windows[:, 1, None])
    hits = valid[:, order[:, :16]].any(axis=2)
    return valid, hits, order


def decomposition(sampled, stored, hit):
    if hit and not stored or stored and not sampled:
        raise ValueError("infeasible hit")
    if not sampled:
        return "sampling"
    if not stored:
        return "storage"
    return "hit" if hit else "ranking"


def run(root):
    result = read(root / "report.json")
    assert result["complete"]
    observed = {row["uid"]: row for row in result["rows"]}
    input_path = ROOT / read(root / "design.json")["input"]
    labels = read(input_path / "matches.json")["val"]
    groups = defaultdict(dict)
    for g in labels:
        groups[g["clip"]][g["id"]] = g
    assert len(groups) == 101 and len(labels) == len(observed) == 444
    counts = defaultdict(Counter)
    out = []
    delta = Counter()
    for key, qs in sorted(groups.items()):
        ids = sorted(qs)
        idx = np.arange(len(ids))
        bounds = [(qs[u]["lo"], qs[u]["hi"]) for u in ids]
        records = [observed[u] for u in ids]
        for w in [8, 32]:
            tag = f"W{w}"
            scores = read(root / f"gpu-{w}/shards/s0/{key}.json")["rows"]
            times = spread(540 - w, 192 - w) + list(range(540 - w, 540))
            valid, hits, order = compare(
                [scores[u]["end"]["scores"] for u in ids], times, bounds
            )
            rotated = hits[idx, np.roll(idx, -1)]
            for i, u in enumerate(ids):
                lo, hi = bounds[i]
                r = records[i]
                assert r["video"] == qs[u]["video"] and r["clip"] == key
                truth = valid[i]
                selected = sorted(times[j] for j in order[i, :16])
                assert scores[u]["end"]["times"] == selected
                sampled = bool(
                    np.any((np.arange(540) / 3 >= lo) & (np.arange(540) / 3 < hi))
                )
                assert (
                    r["sampled"] == sampled
                    and r["stored"][tag] == int(truth.any())
                    and r["hits"][tag] == int(hits[i, i])
                )
                first = np.flatnonzero(truth[order[i]])
                rr = 1 / (int(first[0]) + 1) if len(first) else 0
                assert rr == r["rr"][tag]
                npos = int(truth.sum())
                p = 1 - math.prod(max(0, 192 - j - npos) / (192 - j) for j in range(16))
                assert abs(p - r["expected"][tag]) < 1e-12
                stage = decomposition(sampled, truth.any(), hits[i, i])
                counts[tag][stage] += 1
                if w == 8:
                    assert r["donor"] == ids[(i + 1) % len(ids)] and r["hits"][
                        "rotated"
                    ] == int(rotated[i])
                if len(ids) < 2:
                    continue
                if w == 8:
                    delta[r["video"]] += int(hits[i, i]) - int(rotated[i])
                q = qs[u]["query"].lower()
                other = [j for j in idx if j != i and qs[ids[j]]["query"].lower() != q]
                record = {
                    "id": u,
                    "key": r["video"],
                    "tag": tag,
                    "hit": int(hits[i, i]),
                    "rotated": int(rotated[i]),
                    "mean_other": float(np.delete(hits[i], i).mean()),
                    "other_text": float(hits[i, other].mean()) if other else None,
                    "window": hi - lo,
                    "stage": stage,
                    "stored_slots": npos,
                }
                out.append(record)
    z = result["primary"]
    assert (
        z["videos"] == len(delta)
        and z["net"] == sum(delta.values())
        and exact(list(delta.values())) == z["video_sign_flip_p"]
    )
    summary = {}
    for tag in ["W8", "W32"]:
        group = [r for r in out if r["tag"] == tag]
        assert len(group) == z["n"]
        extra = {}
        for comparison in ["rotated", "mean_other", "other_text"]:
            use = [r for r in group if r[comparison] is not None]
            diffs = [r["hit"] - r[comparison] for r in use]
            extra[comparison] = {
                "n": len(use),
                "hit": sum(r["hit"] for r in use),
                "baseline": sum(r[comparison] for r in use),
                "diff": video_interval([r["key"] for r in use], diffs),
            }
        summary[tag] = extra
    report = {
        "at": reader.now(),
        "complete": True,
        "stages": counts,
        "estimates": summary,
        "rows": out,
        "primary_leave_one": [
            sum(delta.values()) - max(delta.values()),
            sum(delta.values()) - min(delta.values()),
        ],
    }
    write(root / "checked.json", report)
    print(counts, report["primary_leave_one"])
    for tag, v in summary.items():
        for a, t in v.items():
            print(
                tag,
                a,
                t["n"],
                t["hit"],
                t["baseline"],
                t["diff"]["mean"],
                t["diff"]["ci"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out.resolve())
