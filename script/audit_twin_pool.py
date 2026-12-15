"""Re-encode exact early banks from raw arrivals, measuring physical usage and readout identity."""

import argparse
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_twin_rgb import frames, jobs, read, reader, write
from script.report_twin_capacity_order import interval, normalized
from script_core.twin_pool import BUDGET, PacketBank, demand, encode

DESIGN = "7533bc150e6d782152b1f4240ed76b41ac4f73d759b331e5b51554518e478667"
REPLAY = "ec35827a82cdc78a5a6c29a242fc1a3a8086b3a2935f2df0c622214218d80298"
NAMES = ["fixed", "pooled"]


def process(args):
    task, root, record = args
    uid, path, sha, end, case, cache, group = task
    cv2.setNumThreads(1)
    assert reader.sha(path) == sha == record["sha"]
    banks = {k: PacketBank(k == "pooled") for k in NAMES}
    row = {"uid": uid, "group": group, "admitted": 0, "largest_png": 0}
    for k in NAMES:
        row[k] = {"peak": 0, "downgraded": 0, "prior_images": 0}
    for n, (t, x) in enumerate(frames(path, end), 1):
        b = encode(x) if n - 1 in demand(n) else None
        if b is not None:
            row["admitted"] += 1
            row["largest_png"] = max(row["largest_png"], len(b))
        for k, bank in banks.items():
            used, changes = bank.push(t, b)
            r = row[k]
            r["peak"] = max(r["peak"], used)
            r["downgraded"] += len(changes)
            r["prior_images"] += sum(i != n - 1 for i in changes)
        del b, x
    assert n == case["n"] == record["n"]
    row["n"] = n
    ref = np.load(cache, mmap_mode="r", allow_pickle=False)
    for k, bank in banks.items():
        r = row[k]
        fresh = PacketBank(k == "pooled")
        fresh.data[:] = bank.data
        assert fresh.n == n and len(fresh.data) == BUDGET
        diffs = []
        images = []
        codes = []
        for j, (i, t, code, img) in zip(
            case["arms"]["EN"], fresh.readout(), strict=True
        ):
            assert i == case["ordinals"][j] and t == case["times"][j]
            assert hashlib.sha256(ref[j]).hexdigest() == record["rgb"][j]
            diff = int(cv2.norm(img, ref[j], cv2.NORM_L1))
            assert code < 0 or diff == 0
            diffs.append(diff)
            images.append(img)
            codes.append(code)
        rgb = np.stack(images)
        r.update(
            codes=codes,
            errors=diffs,
            changed=sum(v > 0 for v in diffs),
            mae=sum(diffs) / rgb.size,
            digest=hashlib.sha256(rgb).hexdigest(),
        )
        if r["changed"]:
            np.save(root / k / (uid + ".npy"), rgb, allow_pickle=False)
    return row


def summarize(rows, cases):
    stats = {}
    for k in NAMES:
        r = [v[k] for v in rows.values()]
        stats[k] = {
            "peak": max(v["peak"] for v in r),
            "downgraded": sum(v["downgraded"] for v in r),
            "prior_images": sum(v["prior_images"] for v in r),
            "fallback_read": sum(c < 0 for v in r for c in v["codes"]),
            "changed": sum(v["changed"] for v in r),
            "branches_changed": sum(v["changed"] > 0 for v in r),
            "mae": float(np.mean([v["mae"] for v in r])),
        }
    stems = []
    effects = []
    counts = [[0, 0], [0, 0]]
    for uid in rows:
        if uid.endswith("_A"):
            u = uid[:-1]
            assert cases[uid]["question"] == cases[u + "B"]["question"]
            stems.append(normalized(cases[uid]))
            f, p = [
                int(all(not rows[u + b][k]["changed"] for b in "AB")) for k in NAMES
            ]
            counts[f][p] += 1
            effects.append(p - f)
    assert len(stems) == 350 and len(set(stems)) == 329
    stats.update(
        paired=counts,
        effect=interval(stems, effects),
        arrivals=sum(r["n"] for r in rows.values()),
        admitted=sum(r["admitted"] for r in rows.values()),
        max_png=max(r["largest_png"] for r in rows.values()),
    )
    return stats


def run(root, workers):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    replay = ROOT / spec["replay"]
    assert (
        reader.sha(replay / "report.json") == REPLAY
        and reader.sha(replay / "design.json") == spec["replay_design"]
    )
    assert reader.sha(ROOT / spec["source"] / "design.json") == spec["sha"]
    trace = read(replay / "report.json")
    tasks, cases = jobs(replay)
    for k in NAMES:
        (root / k).mkdir()
    rows = {}
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(process, ((t, root, trace["rows"][t[0]]) for t in tasks)):
            rows[r["uid"]] = r
            if len(rows) % 10 == 0:
                write(
                    root / "progress.json",
                    {
                        "at": reader.now(),
                        "completed": len(rows),
                        "arrivals": sum(v["n"] for v in rows.values()),
                    },
                )
                print(len(rows), flush=True)
    stats = summarize(rows, cases)
    assert stats["arrivals"] == trace["arrivals"]
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "design": DESIGN,
            "complete": True,
            "stats": stats,
            "rows": rows,
        },
    )
    print(stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    run(a.out.resolve(), a.workers)
