"""Offline negative check of all H11 reader inputs. No state reconstruction code."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_half_gap import digest, frames, jobs, read, reader, spec, write
from script_core.prefix_bits import packet


def indices(n):
    h = (n + 1) // 2
    points = []
    while 2 ** len(points) < h**3:
        k = len(points)
        i = int(2 ** (k / 3))
        assert i**3 <= 2**k < (i + 1) ** 3
        points.append(i)
    j = len(points) - 1
    ages = (0, 1, 2, 3, 4, 6, 8) if j % 2 == 0 else (0, 1, 2, 3, 4, 5, 7)
    chosen = sorted([0] + [points[j - a] for a in ages])
    assert len(set(chosen)) == 8 and chosen[-1] < h
    return chosen


def one(root, task, rowsha):
    cv2.setNumThreads(1)
    uid, path, sha, end, case, _, group = task
    rowpath = root / "rows" / (uid + ".json")
    assert reader.sha(rowpath) == rowsha
    row = read(rowpath)
    target = indices(case["n"])
    assert [v["i"] for v in row["H11"]] == target
    if group in ("dev", "replica"):
        f = path.parents[2] / "frames" / (uid + ".npy")
        pixels = np.load(f, allow_pickle=False, mmap_mode="r")
        clock = read(path.parents[2] / "cases.json")[uid]["times"]
        stream = ((clock[i], pixels[i]) for i in target)
    else:
        assert reader.sha(path) == sha

        def selected():
            for i, item in enumerate(frames(path, end)):
                if i in target:
                    yield item
                if i == target[-1]:
                    break

        stream = selected()
    result = np.load(root / "7b/frames" / ("H11_" + uid + ".npy"), allow_pickle=False)
    for (timestamp, x), v, y in zip(stream, row["H11"], result, strict=True):
        assert v["t"] == timestamp < end and v["raw"] == digest(x)
        shift = next(
            s for s in range(6) if len(packet(x, s)) <= (1048576 - 8) // 11 - 20
        )
        step = 2**shift
        expected = x.astype(np.uint16) // step * step + step // 2
        assert (
            shift == v["shift"]
            and np.array_equal(y, expected)
            and digest(y) == v["sha"]
        )
    return uid


def run(root, workers):
    _, src = spec(root)
    audit = read(root / "audit.json")
    tasks, _ = jobs(ROOT / src["replay"])
    seen = set()
    with ProcessPoolExecutor(workers) as pool:
        for f in as_completed(
            [pool.submit(one, root, t, audit["rows"][t[0]]) for t in tasks]
        ):
            seen.add(f.result())
            if len(seen) % 50 == 0:
                print(reader.now(), len(seen), flush=True)
    assert seen == audit["rows"].keys() and len(seen) == 700
    write(
        root / "checked_pixels.json",
        {
            "at": reader.now(),
            "complete": True,
            "inputs": reader.sha(root / "7b/frozen_hashes.json"),
            "audit": reader.sha(root / "audit.json"),
            "branches": len(seen),
            "images": 8 * len(seen),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    run(a.out.resolve(), a.workers)
