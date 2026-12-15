"""Real one-pass TwinPast buffers for two complementary paths per policy."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_twin_rgb import SIZE, Slots, frames, jobs, spread
from script.run_twin_capacity_order import freeze, pilot, read, reader, write
from script_core.frame_coupling import coupling

DESIGN = "8b0294b367a24a1e08a3ad250800bcd196583bbc4c10f8297f93c1c6d96cdfb6"
ENTRY = "script/run_twin_coupling.py"
ARMS = ["C0", "C1", "D0", "D1"]
LEASE = 21504


def branch(task):
    dst, (uid, path, sha, end, c, cache, _group) = task
    cv2.setNumThreads(1)
    assert reader.sha(path) == sha
    b = Slots(16, SIZE)
    last = -1
    for i, (t, pixels) in enumerate(frames(path, end), 1):
        assert last < t < end
        b.push(t, memoryview(pixels).cast("B"), spread(i, 16))
        last = t
    assert b.count == c["n"] >= 16 and b.used == 16 and len(b.data) + 8 == 3161352
    ids, times, images = zip(*b.entries(), strict=True)
    assert list(ids) == spread(b.count, 16)
    data = np.stack([np.frombuffer(v, np.uint8).reshape(196, 336, 3) for v in images])
    take = [c["ordinals"].index(j) for j in ids[:8]]
    assert take == c["arms"]["EN"]
    assert np.array_equal(np.load(cache, mmap_mode="r")[take], data[:8])
    np.save(dst / (uid + ".npy"), data, allow_pickle=False)
    views = coupling(data, ids)
    return uid, {
        "question": c["question"],
        "options": c["options"],
        "arms": views,
        "n": b.count,
        "ordinals": list(ids),
        "times": list(times),
        "untimed": ARMS,
        "clock": views,
    }


def prepare(root):
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    assert reader.sha(src / "design.json") == cfg["sha"]
    tasks, _ = jobs(src)
    d = root / "7b"
    dst = d / "frames"
    dst.mkdir(parents=True)
    cases = {}
    with ProcessPoolExecutor(6) as pool:
        for uid, case in pool.map(branch, [(dst, t) for t in tasks]):
            cases[uid] = case
            write(root / "progress.json", {"at": reader.now(), "n": len(cases)})
    assert len(cases) == 700
    write(d / "cases.json", cases)
    write(
        d / "protocol.json",
        {
            "at": reader.now(),
            "model": str(reader.MODEL_7B),
            "lease": LEASE,
            "branches": 700,
            "bytes": 3161352,
        },
    )
    freeze(d, design=DESIGN)
    print("ready", len(cases), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    d = a.out.resolve()
    assert reader.sha(d / "design.json") == DESIGN
    if a.cmd == "prepare":
        prepare(d)
    elif a.cmd == "supervise":
        assert a.gpu
        reader.ROOT = d / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = LEASE
        reader.supervise(d, list(a.gpu))
    else:
        reader.clean.verify(d)
        pilot.work(d, ARMS, large=False)
