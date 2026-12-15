"""Replay half-prefix banks with observation-by-observation byte and gap checks."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_minimax import digest, direct, frames, jobs, read, reader, write
from script.audit_minimax import spec as verify_source
from script_core.half_bank import BUDGET, HEADER, HalfBank
from script_core.half_gap import SETTINGS, check_cycle, gap, guaranteed

DESIGN = "aa8eac196282795573676485e9be07e8e37449b957f5713bd2096c1fce483414"
TAGS = {"H9": 1, "H10": 2, "H11": 3}


def spec(root):
    assert reader.sha(root / "design.json") == DESIGN
    d = read(root / "design.json")
    prior = ROOT / d["source"]
    assert reader.sha(prior / "audit.json") == d["audit_sha"]
    assert reader.sha(prior / "7b/frozen_hashes.json") == d["frozen_sha"]
    assert reader.sha(ROOT / "script_core/half_gap.py") == d["policy_sha"]
    return d, verify_source(prior)


def replay(stream, end):
    banks = {t: HalfBank(m) for t, m in TAGS.items()}
    refs = {t: {} for t in banks}
    last = -1
    for n, (time, x) in enumerate(stream, 1):
        assert last < time < end
        last = time
        scratch = {}
        for t, b in banks.items():
            ids = b.push(time, x, scratch)
            entries = b.entries()
            assert tuple(sorted(entries)) == ids and b.n == n and len(b.data) == BUDGET
            assert guaranteed(n, ids, TAGS[t]) and len(ids) <= 8 + TAGS[t]
            refs[t] = {i: v for i, v in refs[t].items() if i in ids}
            if n - 1 in entries:
                j = entries[n - 1]
                y = b.frame(j)
                assert j[1] == time and np.array_equal(y, direct(x, j[2]))
                assert all(len(scratch[s]) + HEADER.size > b.width for s in range(j[2]))
                refs[t][n - 1] = (time, j[2], digest(y), digest(x))
            assert set(refs[t]) == set(entries)
    results = {}
    for t, b in banks.items():
        clone = HalfBank(TAGS[t])
        clone.data[:] = b.data
        rows = []
        imgs = []
        for i, time, s, y in clone.output():
            ts, ss, sha, raw = refs[t][i]
            assert (time, s, digest(y)) == (ts, ss, sha)
            rows.append({"i": i, "t": ts, "shift": s, "sha": sha, "raw": raw})
            imgs.append(y)
        assert len(rows) == min(8, (n + 1) // 2)
        results[t] = (rows, np.stack(imgs))
    return n, results


def one(root, task, prior, sha_old):
    cv2.setNumThreads(1)
    uid, path, sha, end, case, _, group = task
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
    path = prior / "rows" / (uid + ".json")
    assert reader.sha(path) == sha_old
    old = read(path)
    assert old["n"] == case["n"] == n and old["uid"] == uid
    r = {"uid": uid, "n": n, "design": DESIGN}
    for t, (rows, img) in result.items():
        assert len(rows) == 8
        if t != "H10":
            lookup = {v["i"]: v for v in old["Q" + t[1:]]}
            for v in rows:
                if v["i"] in lookup:
                    assert lookup[v["i"]] == v
        r[t] = rows
        if t == "H11":
            np.save(root / "inputs" / (uid + ".npy"), img, allow_pickle=False)
    write(dst, r)
    return uid, n


def run(root, workers):
    cfg, base = spec(root)
    for r, m in SETTINGS:
        check_cycle(r, m)
    prior = ROOT / cfg["source"]
    old = read(prior / "audit.json")["rows"]
    tasks, _ = jobs(ROOT / base["replay"])
    for f in ("inputs", "rows"):
        (root / f).mkdir(exist_ok=True)
    seen = {}
    with ProcessPoolExecutor(workers) as pool:
        for f in as_completed(
            [pool.submit(one, root, t, prior, old[t[0]]) for t in tasks]
        ):
            u, n = f.result()
            seen[u] = n
            write(
                root / "progress.json",
                {
                    "at": reader.now(),
                    "completed": len(seen),
                    "frames": sum(seen.values()),
                },
            )
            if len(seen) % 50 == 0:
                print(reader.now(), len(seen), flush=True)
    assert seen.keys() == old.keys()
    rows = {u: read(root / "rows" / (u + ".json")) for u in sorted(seen)}
    stats = {}
    for tag in [*TAGS, "Q11", "F", "G", "Q9"]:
        records = (
            rows
            if tag in TAGS
            else {u: read(prior / "rows" / (u + ".json")) for u in rows}
        )
        gaps = [
            gap(r["n"], [v["i"] for v in r[tag]]) / ((r["n"] + 1) // 2)
            for r in records.values()
        ]
        stats[tag] = {
            "mean_gap": float(np.mean(gaps)),
            "max_gap": max(gaps),
            "lossless": sum(v["shift"] == 0 for r in records.values() for v in r[tag]),
            "identical": sum(
                [v["sha"] for v in r[tag]]
                == [v["sha"] for v in records[u[:-1] + "B"][tag]]
                for u, r in records.items()
                if u.endswith("_A")
            ),
        }
    write(
        root / "audit.json",
        {
            "design": DESIGN,
            "complete": len(seen) == 700,
            "frames": sum(seen.values()),
            "stats": stats,
            "rows": {u: reader.sha(root / "rows" / (u + ".json")) for u in rows},
        },
    )
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    run(a.out.resolve(), a.workers)
