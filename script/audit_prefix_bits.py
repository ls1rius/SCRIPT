"""Verify both 1 MiB stores, including every rewrite and every chosen pixel."""

import argparse
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_twin_rgb import frames, jobs, read, reader, write
from script_core.prefix_bits import (
    BUDGET,
    COUNT,
    HEADER,
    BitBank,
    demand,
    packet,
    pixels,
)

DESIGN = "3a258423470ddf84c877427d7a940a93ef01f0479da218ca1a2aa43e549efe7a"
MODES = ("fixed", "pool")


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def direct(x, s):
    return ((x >> s) << s) + ((1 << s) // 2)


def replay(stream):
    banks = {m: BitBank(m == "pool") for m in MODES}
    refs = {}
    previous = {m: {} for m in MODES}
    stats = {
        m: {"peak": 0, "rewrites": 0, "old": 0, "worst_shift": 0, "max_live_error": 0}
        for m in MODES
    }
    sizes = {}
    for n, (t, img) in enumerate(stream, 1):
        ids = set(demand(n))
        refs = {i: r for i, r in refs.items() if i in ids}
        b = None
        if n - 1 in ids:
            refs[n - 1] = (t, img.copy())
            b = packet(img)
            sizes[str(n - 1)] = len(b)
        assert set(refs) == ids
        for m, bank in banks.items():
            used, events = bank.push(t, b)
            assert bank.n == n and len(bank.data) == BUDGET and used <= BUDGET
            st = stats[m]
            st["peak"] = max(st["peak"], used)
            st["rewrites"] += len(events)
            st["old"] += sum(i != n - 1 for i, *_ in events)
            live = bank.entries()
            assert used == COUNT.size + sum(HEADER.size + len(z[3]) for z in live)
            assert [z[0] for z in live] == sorted(ids)
            for i, ts, s, p in live:
                rt, x = refs[i]
                assert rt == ts
                if previous[m].get(i) != (s, p):
                    got = pixels(s, p)
                    assert np.array_equal(got, direct(x, s))
                    err = int(abs(got.astype(np.int16) - x).max())
                    assert err <= (1 << s) // 2
                    st["worst_shift"] = max(s, st["worst_shift"])
                    st["max_live_error"] = max(err, st["max_live_error"])
            previous[m] = {i: (s, p) for i, ts, s, p in live}
        assert all(previous["pool"][i][0] <= previous["fixed"][i][0] for i in ids)
    result = {"n": n, "sizes": sizes}
    for m, bank in banks.items():
        clone = BitBank(bank.pooled)
        clone.data[:] = bank.data
        rows = []
        for i, t, s, img in clone.readout():
            ts, x = refs[i]
            assert t == ts and np.array_equal(img, direct(x, s))
            d = abs(img.astype(np.int16) - x)
            rows.append(
                {
                    "i": i,
                    "t": t,
                    "shift": s,
                    "sha": digest(img),
                    "raw": digest(x),
                    "mae": float(d.mean()),
                    "max": int(d.max()),
                }
            )
        result[m] = {**stats[m], "frames": rows}
    return result


def one(root, task, trace):
    cv2.setNumThreads(1)
    uid, path, sha, end, case, cache, group = task
    dst = root / "rows" / (uid + ".json")
    if dst.exists():
        r = read(dst)
        assert r["uid"] == uid and r["design"] == DESIGN and r["n"] == case["n"]
        return uid, r["n"]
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
    r = replay(stream)
    assert r["n"] == case["n"] and r.pop("sizes") == {
        k: v[1] for k, v in trace["sizes"].items()
    }
    ref = np.load(cache, mmap_mode="r", allow_pickle=False)
    for m in MODES:
        for j, v in zip(case["arms"]["EN"], r[m]["frames"], strict=True):
            assert (
                v["i"] == case["ordinals"][j]
                and v["t"] == case["times"][j] < end
                and digest(ref[j]) == v["raw"]
            )
    r.update(uid=uid, design=DESIGN, group=group)
    write(dst, r)
    return uid, r["n"]


def spec(root):
    assert reader.sha(root / "design.json") == DESIGN
    s = read(root / "design.json")
    assert reader.sha(ROOT / "script_core/prefix_bits.py") == s["codec_sha"]
    assert reader.sha(ROOT / s["trace"] / "report.json") == s["sha"]
    assert reader.sha(ROOT / s["replay"] / "report.json") == s["replay_sha"]
    assert reader.sha(ROOT / s["stems"]) == s["stems_sha"]
    return s


def run(root, workers):
    s = spec(root)
    tasks, _ = jobs(ROOT / s["replay"])
    trace = read(ROOT / s["trace"] / "report.json")["rows"]
    (root / "rows").mkdir(exist_ok=True)
    seen = {}
    with ProcessPoolExecutor(workers) as pool:
        pending = [pool.submit(one, root, t, trace[t[0]]) for t in tasks]
        for f in as_completed(pending):
            uid, n = f.result()
            seen[uid] = n
            write(
                root / "progress.json",
                {
                    "at": reader.now(),
                    "completed": len(seen),
                    "planned": len(tasks),
                    "arrivals": sum(seen.values()),
                },
            )
            if len(seen) % 20 == 0:
                print(reader.now(), len(seen), flush=True)
    assert len(seen) == 700 and sum(seen.values()) == 162638
    write(
        root / "done.json", {"design": DESIGN, "at": reader.now(), "uids": sorted(seen)}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    run(a.out.resolve(), a.workers)
