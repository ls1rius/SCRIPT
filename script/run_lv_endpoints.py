"""Direct one-pass replay of four coupled writer states. No questions."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.replay_state_pair import batch_score, model, read, reader, tape, write
from script_core.endpoint_pairs import ARMS, SIZE, Endpoints, stamp
from script_core.online_retention import spread

DESIGN = "940ab691de4174d22b0c7eabd760b54c56c7d342bc50b29a0b3cf14bbbcd482c"


def one(job):
    root, src, clfpath, k, meta = job
    cv2.setNumThreads(1)
    path = src / "tapes" / k
    assert reader.sha(path) == meta["sha"]
    clf = model(clfpath)
    banks = {m: Endpoints(m) for m in ARMS}
    audit = []
    ticks = []
    stops = 0
    with path.open("rb") as f:
        for i, p in enumerate(tape(f), 1):
            ticks.append(stamp(p))
            # Deduplicate stateless inference for four identical current inputs only.
            current = []

            def calc(seq, cache=current):
                if not cache:
                    cache.append((seq, batch_score(clf, seq)))
                assert cache[0][0] == seq
                return cache[0][1][0]

            for b in banks.values():
                b.push(p, calc)
            if current:
                audit.append([i - 1, *current[0][1]])
            if i in (1, 3, 4, 9, 10, 13, 17, 18, 19, 1728, 1729) or i % 300 == 0:
                banks = {m: Endpoints.restore(bytes(b.data)) for m, b in banks.items()}
                stops += 1
    assert i == meta["n"] and ticks == sorted(set(ticks))
    out = root / "results"
    rows = {}
    for m, b in banks.items():
        dst = out / (k + "." + m)
        dst.write_bytes(b.data)
        times = list(map(stamp, Endpoints.restore(dst.read_bytes()).entries()))
        assert len(times) == 192 and len(b.data) == SIZE
        rows[m] = {"sha": reader.sha(dst), "times": times}
    assert sorted(rows["P0"]["times"] + rows["P1"]["times"]) == sorted(
        rows["S0"]["times"] + rows["S1"]["times"]
    )
    trace = out / (k + ".npz")
    np.savez_compressed(trace, ticks=ticks, audit=audit)
    assert len(audit) >= 12 * len(spread(i // 18, 96))
    return k, {
        "n": i,
        "arms": rows,
        "scores": len(audit),
        "checks": stops,
        "trace": reader.sha(trace),
    }


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    src = ROOT / cfg["streams"] / "gpu"
    streams = read(src / "protocol.json")["streams"]
    (root / "results").mkdir()
    rows = {}
    with ProcessPoolExecutor(6) as pool:
        for k, x in pool.map(
            one, [(root, src, ROOT / cfg["model"], k, v) for k, v in streams.items()]
        ):
            rows[k] = x
            write(
                root / "progress.json",
                {"at": reader.now(), "completed": len(rows), "planned": 83},
            )
    assert len(rows) == 83
    write(root / "replay.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
