"""Replay each LVBench stream into one image store and a versioned event log."""

from pathlib import Path
import sys, time
from multiprocessing import Pool
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.build_lv_vocabulary import DESIGN, read, write, reader
from script_core.lv_journal import Journal, HEADER, ROOM, CAP, SIZE, IMAGES
from script.run_lv_edge import fit, tape

BOOK_SHA = "b03310f91f40db7ae855204ae7598956c697faa53efe6da1eec029fbc1ed6f00"


def paths(root):
    assert (
        reader.sha(root / "design.json") == DESIGN
        and reader.sha(root / "codebook.bin") == BOOK_SHA
    )
    spec = read(root / "design.json")
    src = ROOT / spec["continuous"]
    assert reader.sha(src / "design.json") == spec["continuous_sha"]
    return src


def replay(job):
    root, src, k = job
    v = read(src / "verified" / (k + ".json"))
    f = src / "gpu/shards/s0" / (k + ".npz")
    assert reader.sha(f) == v["input"]
    with np.load(f) as z:
        keys, ts = z["keys"], z["ts"]
    ref = src / "states" / (k + ".U")
    assert reader.sha(ref) == v["arms"]["U"]["sha"]
    path = src / "gpu/tapes" / k
    assert reader.sha(path) == read(src / "gpu/protocol.json")["streams"][k]["sha"]
    state = Journal(k, (root / "codebook.bin").read_bytes())
    mat = state.matrix()
    t = time.process_time()
    elapsed = 0.0
    with path.open("rb") as stream:
        for i, p in enumerate(tape(stream)):
            assert HEADER.unpack_from(p)[0] == ts[i]
            packet = fit(p, ROOM).ljust(ROOM, b"\0") + keys[i].tobytes()
            t0 = time.process_time()
            state.push(packet, mat)
            elapsed += time.process_time() - t0
    state.close()
    cpu = time.process_time() - t
    assert state.header[2] == len(ts) == v["n"] <= CAP
    assert state.images.data == ref.read_bytes()
    output = root / "states" / k
    output.write_bytes(state.encode())
    copy = Journal.restore(output.read_bytes())
    assert copy.header == state.header and len(copy.encode()) == SIZE
    assert np.array_equal(copy.records()["ms"], ts)
    for i in [0, len(ts) // 2, len(ts) - 1]:
        snap = copy.snapshot(i)
        assert snap == state.snapshot(i) and snap["source"] == k and snap["ms"] == ts[i]
    write(
        root / "verified" / (k + ".json"),
        dict(
            n=len(ts),
            sha=reader.sha(output),
            cpu=cpu,
            update_cpu=elapsed,
            input=v["input"],
            images=reader.sha(ref),
        ),
    )
    return k


def run(root):
    src = paths(root)
    ids = list(read(src / "gpu/protocol.json")["streams"])
    assert len(ids) == 83
    (root / "states").mkdir(exist_ok=True)
    (root / "verified").mkdir(exist_ok=True)
    with Pool(5) as pool:
        while True:
            pending = [
                k for k in ids if not (root / "verified" / (k + ".json")).exists()
            ]
            if not pending:
                break
            jobs = [
                (root, src, k)
                for k in pending
                if (src / "verified" / (k + ".json")).exists()
            ]
            if not jobs:
                if (src / "gpu/control/queue_status.json").exists() and read(
                    src / "gpu/control/queue_status.json"
                )["state"] not in ("complete", "running", "waiting_for_gpu"):
                    raise RuntimeError("source stopped")
                time.sleep(12)
                continue
            for k in pool.imap_unordered(replay, jobs):
                print(k, "sealed", flush=True)
                write(
                    root / "progress.json",
                    dict(
                        at=reader.now(),
                        planned=len(ids),
                        completed=len(list((root / "verified").glob("*.json"))),
                    ),
                )
    meta = {k: read(root / "verified" / (k + ".json")) for k in ids}
    assert sum(v["n"] for v in meta.values()) == 340416
    write(root / "metrics.json", meta)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
