"""Verify each live compressed state, including reuse of bit-identical payloads."""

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
from script_core.overflow_codec import RescueBank, restore
from script_core.twin_pool import BUDGET, COUNT, HEADER, demand

DESIGN = "0ae7cd57d476a1282ca4ea76e7f47b0e0a920f65b816bcdb1a4501738d3b1f0c"


def digest(x):
    return hashlib.sha256(x).digest()


def run_one(args):
    cv2.setNumThreads(1)
    task, trace = args
    uid, path, sha, end, case, cache, group = task
    if group in ("dev", "replica"):
        x = np.load(
            path.parents[2] / "frames" / (uid + ".npy"),
            mmap_mode="r",
            allow_pickle=False,
        )
        times = read(path.parents[2] / "cases.json")[uid]["times"]
        stream = zip(times, x, strict=True)
    else:
        assert reader.sha(path) == sha
        stream = frames(path, end)
    bank = RescueBank()
    actual = {}
    audit = {}
    previous = {}
    peak = 0
    changes = []
    for n, (t, img) in enumerate(stream, 1):
        assert t < end
        used, events, png = bank.arrive(t, img)
        if png:
            actual[str(n - 1)] = png
            audit[n - 1] = (t, digest(img))
        changes.extend((n, *v) for v in events)
        live = bank.entries()
        assert bank.n == n and {v[0] for v in live} == set(demand(n))
        assert len(bank.data) == BUDGET and used <= BUDGET
        assert COUNT.size + sum(HEADER.size + abs(v[2]) for v in live) == used
        for j, ts, c, b in live:
            assert ts == audit[j][0]
            if c > 0 and (j not in previous or b != previous[j]):
                assert digest(restore(c, b)) == audit[j][1]
        previous = {j: b for j, _, _, b in live}
        peak = max(peak, used)
    assert n == case["n"] and actual == {k: v[1] for k, v in trace["sizes"].items()}
    copied = RescueBank()
    copied.data[:] = bank.data
    ref = np.load(cache, mmap_mode="r", allow_pickle=False)
    diff = []
    for pos, (j, ts, c, img) in zip(case["arms"]["EN"], copied.readout(), strict=True):
        assert case["ordinals"][pos] == j and case["times"][pos] == ts
        err = cv2.norm(img, ref[pos], cv2.NORM_L1)
        assert c < 0 or err == 0
        diff.append(err)
    assert bool(changes) == (trace["need"]["residual"]["pooled"] > BUDGET)
    return {
        "uid": uid,
        "n": n,
        "peak": peak,
        "changes": changes,
        "yuv": sum(c < 0 for _, _, _, c in changes),
        "different": sum(v > 0 for v in diff),
        "admitted": len(actual),
    }


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    s = read(root / "design.json")
    trace = ROOT / s["trace"] / "report.json"
    replay = ROOT / s["replay"]
    assert (
        reader.sha(trace) == s["sha"]
        and reader.sha(replay / "report.json") == s["replay_sha"]
    )
    refs = read(trace)["rows"]
    tasks, _ = jobs(replay)
    rows = {}
    with ProcessPoolExecutor(7) as pool:
        for r in pool.map(run_one, ((t, refs[t[0]]) for t in tasks)):
            rows[r["uid"]] = r
            if len(rows) % 10 == 0:
                print(len(rows), flush=True)
    stats = {
        key: sum(r[key] for r in rows.values())
        for key in ("admitted", "n", "yuv", "different")
    }
    events = [e for r in rows.values() for e in r["changes"]]
    stats.update(
        peak=max(r["peak"] for r in rows.values()),
        branches=sum(bool(r["changes"]) for r in rows.values()),
        webp_attempts=sum(c > 0 for _, _, _, c in events),
        accepted=sum(0 < c < old for _, _, old, c in events),
    )
    assert len(rows) == 700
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
    print(stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out.resolve())
