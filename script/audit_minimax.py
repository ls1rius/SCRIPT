"""Check causal fixed-slot recovery on all TwinPast streams. References stay outside the bank."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_prefix_bits import digest, direct, frames, jobs, read, reader, write
from script_core.minimax_bank import BUDGET, CAPS, Bank
from script_core.minimax_prefix import (
    CUTS,
    bound,
    certificate,
    schedule,
    target,
    verify,
)

bound = lru_cache(None)(bound)
target = lru_cache(4096)(target)
DESIGN = "f225d425159acd6114859150669b5818c6f1e6ffa72b11d6e8a21547138b7d80"


def replay(stream, end):
    banks = {m: Bank(m) for m in CAPS}
    refs = {m: {} for m in banks}
    prev = -1
    for n, (t, x) in enumerate(stream, 1):
        assert prev < t < end
        prev = t
        cache = {}
        for m, b in banks.items():
            ids = b.push(t, x, cache)
            e = b.entries()
            assert tuple(sorted(e)) == ids and b.n == n and len(b.data) == BUDGET
            if n >= 8 and m != "G":
                assert len(set(ids).intersection(target(n))) >= bound(CAPS[m])
            refs[m] = {i: r for i, r in refs[m].items() if i in e}
            if n - 1 in e:
                item = e[n - 1]
                s = item[2]
                y = b.frame(item)
                assert item[1] == t and np.array_equal(y, direct(x, s))
                refs[m][n - 1] = (t, s, digest(y), digest(x))
            assert set(refs[m]) == set(e)
    results = {}
    for m, b in banks.items():
        clone = Bank(m)
        clone.data[:] = b.data
        rows = []
        imgs = []
        for i, t, s, y in clone.output():
            tt, ss, h, raw = refs[m][i]
            assert (t, s, digest(y)) == (tt, ss, h)
            rows.append({"i": i, "t": t, "shift": s, "sha": h, "raw": raw})
            imgs.append(y)
        results[m] = (rows, np.stack(imgs))
    return n, results


def one(root, task, qa, old):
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
        stream = zip(read(path.parents[2] / "cases.json")[uid]["times"], x, strict=True)
    else:
        assert reader.sha(path) == sha
        stream = frames(path, end)
    n, result = replay(stream, end)
    assert n == case["n"]
    ref = np.load(cache, allow_pickle=False, mmap_mode="r")
    r = {"uid": uid, "n": n, "group": group, "design": DESIGN}
    for m, (rows, img) in result.items():
        if m in ("G", "F"):
            ids = case["arms"]["AN" if m == "G" else "EN"]
            for j, v in zip(ids, rows, strict=True):
                assert (v["i"], v["t"], v["raw"]) == (
                    case["ordinals"][j],
                    case["times"][j],
                    digest(ref[j]),
                )
            name = old[m]
            saved = (
                np.load(qa / "frames" / (name + ".npy"), allow_pickle=False)
                if name
                else ref[ids]
            )
            assert np.array_equal(saved, img)
        else:
            np.save(root / "inputs" / (m + "_" + uid + ".npy"), img, allow_pickle=False)
        r[m] = rows
    write(dst, r)
    return uid, n


def spec(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    for k, f in (
        ("replay", "report.json"),
        ("prior", "7b_report.json"),
        ("qa", "report.json"),
    ):
        assert reader.sha(ROOT / cfg[k] / f) == cfg[k + "_sha"]
    for k, f in (("codec", "prefix_bits"), ("policy", "minimax_prefix")):
        assert reader.sha(ROOT / "script_core" / (f + ".py")) == cfg[k + "_sha"]
    return cfg


def run(root, workers):
    cfg = spec(root)
    proof = {
        k: {"worst": verify(schedule(k), k), "table": schedule(k)} for k in range(8, 15)
    }
    write(
        root / "theorem.json",
        {
            "cycles": proof,
            "cuts": [
                {"stops": t, "charges": c, "prices": certificate(t, c)} for t, c in CUTS
            ],
        },
    )
    tasks, _ = jobs(ROOT / cfg["replay"])
    qa = ROOT / cfg["qa"] / "7b"
    old = read(qa / "assignments.json")
    for f in ("inputs", "rows"):
        (root / f).mkdir(exist_ok=True)
    seen = {}
    with ProcessPoolExecutor(workers) as pool:
        for f in as_completed(
            [pool.submit(one, root, t, qa, old[t[0]]) for t in tasks]
        ):
            uid, n = f.result()
            seen[uid] = n
            write(
                root / "audit_progress.json",
                {
                    "at": reader.now(),
                    "completed": len(seen),
                    "frames": sum(seen.values()),
                    "planned": len(tasks),
                },
            )
            if len(seen) % 25 == 0:
                print(reader.now(), len(seen), flush=True)
    rows = [read(root / "rows" / (uid + ".json")) for uid in sorted(seen)]
    stats = {}
    for m in CAPS:
        hits = [
            len(set(target(r["n"])).intersection(v["i"] for v in r[m])) for r in rows
        ]
        stats[m] = {
            "mean": float(np.mean(hits)),
            "worst": min(hits),
            "lossless": float(np.mean([v["shift"] == 0 for r in rows for v in r[m]])),
        }
    write(
        root / "audit.json",
        {
            "design": DESIGN,
            "complete": len(rows) == 700,
            "stats": stats,
            "frames": sum(seen.values()),
            "rows": {
                r["uid"]: reader.sha(root / "rows" / (r["uid"] + ".json")) for r in rows
            },
        },
    )
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    run(a.out.resolve(), a.workers)
