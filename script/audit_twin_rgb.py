"""Independent one-pass fixed-byte replay of all TwinPast branches."""

import argparse
import hashlib
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_pair_stream import frames
from script.run_order_extension import read, reader, verify, write
from script_core.early_memory import advance, demand, spread
from script_core.image_slots import Slots

DESIGN = "7c9f39c9df4eaa10048214124a0100d1bc16e95d97de48774979de719fbb178f"
SIZE = 336 * 196 * 3


def replay(stream, end, size=SIZE):
    e, a = Slots(14, size), Slots(8, size)
    prev = -1
    for n, (t, image) in enumerate(stream, 1):
        if not prev < t < end:
            raise ValueError("frame past cutoff or timestamps out of order")
        prev = t
        rgb = memoryview(image).cast("B")
        e.push(t, rgb, demand(n))
        a.push(t, rgb, advance([i for i, _, _ in a.entries()], n))
    assert e.count == a.count
    return e, a


def branch(task):
    uid, path, sha, end, case, cache, group = task
    cv2.setNumThreads(1)
    assert reader.sha(path) == sha
    e, a = replay(frames(path, end), end)
    n = e.count
    assert n == case["n"] and abs(n - 4 * end) <= 2
    ref = np.load(cache, allow_pickle=False, mmap_mode="r")
    assert ref.shape == (len(case["ordinals"]), 196, 336, 3) and ref.dtype == np.uint8
    digests = {}
    for tag, b in [("E", e), ("A", a)]:
        choice = spread(n, 16)[:8] if tag == "E" else [i for i, _, _ in b.entries()]
        live = {i: (t, rgb) for i, t, rgb in b.entries()}
        seq = case["arms"][tag + "N"]
        assert choice == [case["ordinals"][j] for j in seq]
        assert case["arms"][tag + "B"] == seq[:1] + seq[6:0:-1] + seq[-1:]
        for j, i in zip(seq, choice, strict=True):
            t, rgb = live[i]
            assert t == case["times"][j] and rgb == memoryview(ref[j]).cast("B")
            digests[j] = hashlib.sha256(rgb).hexdigest()
    assert sorted(digests) == list(range(len(ref)))
    return {
        "uid": uid,
        "group": group,
        "n": n,
        "sha": sha,
        "end": end,
        "rgb": [digests[j] for j in range(len(ref))],
    }


def jobs(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    src = ROOT / spec["source"]
    study = ROOT / spec["study"]
    assert reader.sha(src / "design.json") == spec["sha"]
    cohort, pilot, meta = verify(study)
    d = src / "7b"
    reader.clean.verify(d)
    cases = read(d / "cases.json")
    tasks = []
    for group, ids in read(d / "groups.json").items():
        if group in ("dev", "replica"):
            records = read(
                Path(cohort["paths"][1 if group == "dev" else 2]) / "cases.json"
            )
        for pair in ids:
            q = meta[pair]
            for b in "AB":
                uid = pair + "_" + b
                if group in ("dev", "replica"):
                    base = ROOT / spec[group]
                    c = records[uid]
                else:
                    base = pilot if pair in cohort["pilot"] else study
                    c = read(study / "decoded" / (uid + ".json"))
                f = base / q["video_" + b.lower()]
                assert f.is_file()
                tasks.append(
                    (
                        uid,
                        f,
                        c["video_sha256"],
                        q["t_query"],
                        cases[uid],
                        d / "frames" / (uid + ".npy"),
                        group,
                    )
                )
    assert len(tasks) == len({r[0] for r in tasks}) == 700
    return tasks, cases


def summarize(cases, rows):
    out = []
    for uid, r in rows.items():
        if not uid.endswith("_A"):
            continue
        v = uid[:-1] + "B"
        c = cases[uid]
        assert all(c[k] == cases[v][k] for k in ["arms", "ordinals", "times", "n"])
        diff = [int(x != y) for x, y in zip(r["rgb"], rows[v]["rgb"], strict=True)]
        e, a = [c["arms"][arm] for arm in ["EN", "AN"]]
        t = c["times"]
        z = {
            "pair": uid[:-2],
            "group": r["group"],
            "shared": len(set(e) & set(a)),
            "fixed": sum(i == j for i, j in zip(e, a, strict=True)),
            "last_shift": t[a[-1]] - t[e[-1]],
        }
        for name, arm in [("E", e), ("A", a)]:
            z[name] = {
                "last": t[arm[-1]] / r["end"],
                "different": sum(diff[j] for j in arm),
                "middle": sum(diff[j] for j in arm[1:-1]),
                "end_diff": diff[arm[-1]],
            }
        out.append(z)
    return out


def run(root, workers):
    tasks, cases = jobs(root)
    rows = {}
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(branch, tasks):
            rows[row["uid"]] = row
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
    pairs = summarize(cases, rows)
    assert len(pairs) == 350
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "design": DESIGN,
            "complete": True,
            "arrivals": sum(v["n"] for v in rows.values()),
            "pairs": pairs,
            "rows": rows,
            "shared": Counter(p["shared"] for p in pairs),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    run(args.out.resolve(), args.workers)
