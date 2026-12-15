"""Replay frozen image scores from fresh four-frame windows, then read closed banks."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.replay_state_pair import batch_score, model
from script.run_state_pair_query import (
    CLIP,
    LEASE,
    PairBank,
    freeze,
    motion,
    read,
    reader,
    tape,
    tasks,
    validate,
    work,
    write,
)
from script_core.state_pair_flex import SIZE, Flex

DESIGN = "101dbcc0122664c162b8906de8a98d14beec1b773da9a80aa9feb2decd14bf97"
ENTRY = "script/run_state_flex.py"
ARMS = ("learned", "motion")


def replay(job):
    d, src, k, info = job
    cv2.setNumThreads(1)
    clf = model(src)
    p = src / "tapes" / (k + ".tape")
    assert reader.sha(p) == info["tape"]
    fixed = PairBank()
    flex = Flex()
    base = Flex()
    logs = []

    def calc(seq):
        v = batch_score(clf, seq)
        logs.append(v)
        return v[0]

    with p.open("rb") as f:
        for n, packet in enumerate(tape(f), 1):
            flex.push(packet, calc)
            base.push(packet, motion)
            fixed.push(packet, lambda seq: logs[-1][0])
            if n in (1, 4, 17, 18, 256, 399, 540):
                flex, base = [Flex.restore(bytes(b.storage)) for b in (flex, base)]
    assert n == 540 and fixed.storage == (src / "replay" / (k + ".bank")).read_bytes()
    assert np.array_equal(
        np.array(logs).reshape(30, 15, 2), np.load(src / "replay" / (k + ".npy"))
    )
    with p.open("rb") as f:
        ref = list(tape(f))
    meta = {}
    for arm, bank in zip(ARMS, (flex, base), strict=True):
        pairs = bank.read()
        assert len(pairs) == 30 and all(
            x == ref[validate(x)] for pair in pairs for x in pair
        )
        path = d / arm / k
        path.write_bytes(bank.storage)
        meta[arm] = reader.sha(path)
    return k, meta


def prepare(root):
    cfg = read(root / "design.json")
    src, jobs, _ = tasks(ROOT / cfg["readout"])
    assert src == ROOT / cfg["source"]
    d = root / "gpu"
    for a in ARMS:
        (d / a).mkdir(parents=True)
    info = read(src / "replay.json")
    meta = {}
    with ProcessPoolExecutor(6) as pool:
        for k, v in pool.map(replay, [(d, src, k, w) for k, w in info.items()]):
            meta[k] = v
            write(root / "progress.json", {"at": reader.now(), "n": len(meta)})
    assert len(meta) == 139
    write(
        d / "protocol.json",
        {
            "at": reader.now(),
            "lease": LEASE,
            "clip": str(CLIP),
            "bytes": SIZE,
            "banks": meta,
        },
    )
    write(d / "queries.json", jobs)
    freeze(d, design=DESIGN)
    print("prepared", len(meta), flush=True)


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
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = LEASE
        reader.ENTRY = ENTRY
        reader.ROOT = d / "runtime"
        reader.supervise(d, list(a.gpu))
    else:
        work(d, Flex, ARMS)
