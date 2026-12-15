"""Exercise the actual serialized policy, including restart at partial windows."""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.prepare_state_pair import DESIGN, inputs, read, reader, tape, write
from script_core.state_pair import BLOCK, GAP, PHASES
from script_core.state_pair_bank import SIZE, PairBank, batch_score, validate


def model(root):
    info = read(root / "fit.json")
    assert reader.sha(root / "design.json") == info["design"] == DESIGN
    assert reader.sha(ROOT / "script_core/state_pair.py") == info["feature_source"]
    assert reader.sha(root / "model.joblib") == info["sha"]
    return joblib.load(root / "model.joblib")


def replay(job):
    root, k = job
    cv2.setNumThreads(1)
    predict = model(root)
    path = root / "tapes" / (k + ".tape")
    meta = read(path.with_suffix(".capture.json"))
    assert reader.sha(path) == meta["sha"]
    bank = PairBank()
    scores = []
    start = time.perf_counter()

    def score(packets):
        z = batch_score(predict, packets)
        scores.append(z)
        return z[0]

    stops = {1, 3, 4, 17, 18, 19, 140, 256, 427, 538, 540}
    checks = {}
    with path.open("rb") as f:
        for i, packet in enumerate(tape(f), 1):
            bank.push(packet, score)
            assert len(bank.storage) == SIZE and bank.n == i
            if i in stops:
                bank = PairBank.restore(bytes(bank.storage))
                checks[str(i)] = [validate(a) for a, b in bank.read()]
    assert bank.n == 540 and len(scores) == 30 * PHASES
    elapsed = time.perf_counter() - start
    folder = root / "replay"
    dest = folder / (k + ".bank")
    dest.write_bytes(bank.storage)
    final = PairBank.restore(dest.read_bytes())
    # Independently compare all retained packets to their sources after closing the stream.
    with path.open("rb") as f:
        ref = list(tape(f))
    assert all(p == ref[validate(p)] for pair in final.read() for p in pair)
    x = np.asarray(scores).reshape(30, PHASES, 2)
    for n, ids in checks.items():
        assert ids == [
            b * BLOCK + int(row[: int(n) - b * BLOCK - GAP].argmax())
            for b, row in enumerate(x[:, :, 0])
            if int(n) > b * BLOCK + GAP
        ]
    np.save(folder / (k + ".npy"), x)
    return {
        "key": k,
        "sha": reader.sha(dest),
        "score_sha": reader.sha(folder / (k + ".npy")),
        "tape": meta["sha"],
        "bytes": dest.stat().st_size,
        "seconds": elapsed,
        "checks": checks,
    }


def run(root):
    groups = inputs(root)
    (root / "replay").mkdir(exist_ok=True)
    assert read(root / "fit.json")["train"] == groups["train"]
    order = groups["val"]
    rows = {}
    with ProcessPoolExecutor(6) as pool:
        for r in pool.map(replay, [(root, k) for k in order]):
            rows[r["key"]] = r
            write(
                root / "replay_progress.json",
                {"at": reader.now(), "n": len(rows), "total": len(order)},
            )
    write(root / "replay.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
