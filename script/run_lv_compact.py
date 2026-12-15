"""Causal playback followed by reference-only checks of every sealed record."""

from pathlib import Path
from multiprocessing import Pool
import sys, time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_journal import (
    read,
    write,
    reader,
    paths,
    tape,
    fit,
    Journal,
    HEADER,
    ROOM,
)
from script_core.lv_compact import Compact, SIZE, LOG


def replay(args):
    root, src, dense, k = args
    info = read(src / "verified" / (k + ".json"))
    stream = dense / "gpu/tapes" / k
    path = dense / "gpu/shards/s0" / (k + ".npz")
    assert (
        reader.sha(path) == info["input"]
        and reader.sha(stream) == read(dense / "gpu/protocol.json")["streams"][k]["sha"]
    )
    state = Compact(k, (src / "codebook.bin").read_bytes())
    mat = state.matrix()
    with np.load(path) as z:
        keys = z["keys"]
    start = time.process_time()
    cpu = 0
    resumes = 0
    with stream.open("rb") as f:
        for i, p in enumerate(tape(f)):
            packet = fit(p, ROOM).ljust(ROOM, b"\0") + keys[i].tobytes()
            t = time.process_time()
            state.push(packet, mat)
            cpu += time.process_time() - t
            if i % 500 == 499:
                state = Compact.restore(state.encode())
                resumes += 1
    state.close()
    elapsed = time.process_time() - start
    assert state.header[2] == i + 1 == len(keys)
    out = root / "states" / k
    out.write_bytes(state.encode())
    copy = Compact.restore(out.read_bytes())
    assert reader.sha(src / "states" / k) == info["sha"]
    ref = Journal.restore((src / "states" / k).read_bytes())
    assert ref.header[1:] == copy.header[1:] and ref.images.data == copy.images.data
    assert np.array_equal(ref.records(), copy.records())
    start = time.process_time()
    for j in range(i + 1):
        assert ref.at(j) == copy.at(j)
    lookup = time.process_time() - start
    for j in [0, 15, 16, i // 2, i - 1, i]:
        assert copy.snapshot(j) == ref.snapshot(j)
    return k, dict(
        n=i + 1,
        resumes=resumes,
        cpu=elapsed,
        push=cpu,
        lookup_check=lookup,
        sha=reader.sha(out),
    )


def run(root):
    assert (
        reader.sha(root / "design.json")
        == "be1809bdc1781c60a0ff19eae7ad1579d9da44508c4d7bb5e0edadcf20403625"
    )
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    assert reader.sha(src / "report.json") == cfg["sha"]
    dense = paths(src)
    (root / "states").mkdir()
    jobs = [(root, src, dense, k) for k in read(src / "metrics.json")]
    results = {}
    with Pool(5) as pool:
        for k, v in pool.imap_unordered(replay, jobs):
            results[k] = v
            write(root / "progress.json", dict(done=len(results), at=reader.now()))
    assert len(results) == 83
    totals = {
        m: sum(v[m] for v in results.values())
        for m in ("n", "resumes", "cpu", "push", "lookup_check")
    }
    print(SIZE, LOG, totals)
    write(
        root / "report.json", dict(size=SIZE, log=LOG, totals=totals, results=results)
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
