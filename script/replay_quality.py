"""Replay complete causal quality allocation schedules and independently check every eviction."""

import argparse
import hashlib
import heapq
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_adaptive_quality import DESIGN, Key8, rank, read, reader, write
from script_core.adaptive_quality import LIMIT, AdaptiveBank, K, UniformBank
from script_core.packet_stream import COUNTER
from script_core.quality_codec import EXTRA, LOW, STRIDE

ARMS = ("adaptive", "random", "uniform")
CLASSES = {"adaptive": AdaptiveBank, "random": AdaptiveBank, "uniform": UniformBank}


def replay(root, folder, k, c, original):
    path = root / "options" / (k + ".dat")
    meta = read(path.with_suffix(".json"))
    assert (
        reader.sha(path) == meta["sha"]
        and path.stat().st_size == len(meta["ids"]) * STRIDE
    )
    ref = read(folder / (k + ".json"))
    dst = folder / (k + ".npz")
    assert reader.sha(dst) == ref["sha"]
    with np.load(dst) as z:
        ids = z["ids"]
        keys = z["keys"]
    assert (
        ids.tolist() == meta["ids"] and len(ids) == ref["calls"] and c["n"] == ref["n"]
    )
    prior = np.load(root / "prior.npy")
    states = [AdaptiveBank(prior), AdaptiveBank(None)]
    # Independent audit state is never consulted by the allocation itself.
    masks = [{}, {}]
    queue = []
    uniform = {}
    seen = 0
    peak = 0
    displaced = [0, 0]
    with path.open("rb") as f:
        for i in range(c["n"]):
            r = -rank(i)
            admit = len(queue) < 192 or r > queue[0][0]
            item = ()
            if admit:
                if len(queue) == 192:
                    _, drop = heapq.heapreplace(queue, (r, i))
                    del uniform[drop]
                    for m in masks:
                        m.pop(drop, None)
                else:
                    heapq.heappush(queue, (r, i))
                assert ids[seen] == i
                code = keys[seen].tobytes()
                buf = f.read(STRIDE)
                item = (buf[:LOW], code, buf[-EXTRA:])
                uniform[i] = buf[LOW:-EXTRA] + code
                q = keys[seen].astype(float)
                val = np.sum(prior * q) / np.sqrt(np.sum(q**2))
                rnd = int(
                    hashlib.sha256(("quality-v1/" + str(i)).encode()).hexdigest(), 16
                )
                for j, score in enumerate((val, rnd)):
                    masks[j][i] = score
                    if len(masks[j]) > K:
                        lose = min(masks[j], key=lambda t, m=masks[j]: (m[t], -t))
                        displaced[j] += int(lose != i)
                        del masks[j][lose]
                seen += 1
            for j, bank in enumerate(states):
                assert bank.push(*item) == admit
                peak = max(peak, bank.size)
                if admit:
                    assert (
                        bank.extra.keys() == masks[j].keys()
                        and bank.base.keys() == uniform.keys()
                    )
                if (i + 1) % 300 == 0:
                    data = bank.dump()
                    states[j] = AdaptiveBank.restore(data, bank.prior)
                    assert states[j].dump() == data
        assert seen == len(ids) and not f.read(1)
    assert peak == LIMIT
    orig = Path(original) / (k + ".key8")
    assert reader.sha(orig) == c["old"]
    standard = Key8.restore(orig.read_bytes())
    hashes = {}
    for tag, buf in zip(
        ARMS,
        [
            states[0].dump(),
            states[1].dump(),
            COUNTER.pack(c["n"]) + b"".join(uniform.values()),
        ],
        strict=True,
    ):
        b = CLASSES[tag].restore(buf)
        assert (
            len(buf) <= 2**20
            and b.times() == standard.times()
            and np.array_equal(b.matrix(), standard.matrix())
        )
        dest = root / tag / k
        dest.write_bytes(buf)
        hashes[tag] = reader.sha(dest)
    return k, {
        "hashes": hashes,
        "admitted": seen,
        "n": c["n"],
        "peak": peak,
        "displaced": displaced,
    }


def run(root, watch):
    assert reader.sha(root / "design.json") == DESIGN
    folders = sorted(root.glob("gpu-*"))
    assert len(folders) == 4
    for a in ARMS:
        (root / a).mkdir(exist_ok=True)
    while True:
        status = [read(g / "control/queue_status.json")["state"] for g in folders]
        if "failed" in status or "Traceback" in (root / "codec.log").read_text():
            raise RuntimeError("upstream failed")
        if (
            status == ["complete"] * 4
            and (root / "codec.json").exists()
            and read(root / "codec.json")["completed"] == 83
        ):
            break
        if not watch:
            raise ValueError("incomplete")
        time.sleep(5)
    shared = ROOT / read(root / "design.json")["prior"]
    assert (
        reader.sha(shared / "features.npy") == read(root / "design.json")["prior_sha"]
    )
    assert np.array_equal(
        np.load(root / "prior.npy"),
        np.load(shared / "features.npy").mean(0, dtype=np.float64).astype("float32"),
    )
    jobs = []
    for g in folders:
        reader.clean.verify(g)
        spec = read(g / "protocol.json")
        jobs.extend(
            (root, g / "shards/s0", k, c, spec["source"])
            for k, c in spec["cases"].items()
        )
    rec = {}
    with ProcessPoolExecutor(10) as pool:
        for fut in as_completed([pool.submit(replay, *job) for job in jobs]):
            k, result = fut.result()
            assert k not in rec
            rec[k] = result
            write(
                root / "progress.json",
                {"at": reader.now(), "completed": len(rec), "planned": 83},
            )
    assert (
        len(rec) == 83
        and sum(r["admitted"] for r in rec.values()) == 63242
        and sum(r["n"] for r in rec.values()) == 340416
    )
    write(
        root / "replay.json",
        {
            "at": reader.now(),
            "complete": True,
            "prior": reader.sha(root / "prior.npy"),
            "records": rec,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    run(a.out.resolve(), a.watch)
