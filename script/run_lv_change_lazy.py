"""Replay one independent store and count actual thumbnail and state writes."""

from pathlib import Path
from multiprocessing import Pool
import sys, time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_change_dependency import inputs, reader, read, write, tape
from script_core.lv_change_lazy import Lazy, BYTES, TINY, HEADER, HEAD, PACKED, META
from script_core.lv_mixed import BIG, LOG

DESIGN = "a3beba6e09d03e250b1bf8596c3e690964c9f3df720f0a5809167d3a84cc2d09"


def source(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    prev = ROOT / cfg["source"]
    assert (
        reader.sha(prev / "design.json") == cfg["design"]
        and reader.sha(prev / "check.sha") == cfg["writer"]
    )
    _, dense, journal = inputs(prev)
    return prev, dense, journal


def replay(job):
    root, dense, journal, k, ref, digest = job
    src = dense / "gpu/tapes" / k
    vec = dense / "gpu/shards/s0" / (k + ".npz")
    assert reader.sha(src) == digest and reader.sha(vec) == ref["input"]
    with np.load(vec) as z:
        ts, keys = z["ts"], z["keys"]
    s = Lazy(k, (journal / "codebook.bin").read_bytes())
    mat = s.matrix()
    elapsed = 0.0
    restarts = 0
    encoded = []
    start = time.process_time()
    with src.open("rb") as stream:
        for i, p in enumerate(tape(stream)):
            assert HEADER.unpack_from(p)[0] == ts[i]
            tick = time.process_time()
            flag = s.push(p, keys[i], mat)
            elapsed += time.process_time() - tick
            encoded.append(flag)
            if i % 509 == 177:
                s = Lazy.restore(s.encode())
                restarts += 1
    s.close()
    clock = time.process_time() - start
    path = root / "states" / k
    path.write_bytes(s.encode())
    obj = Lazy.restore(path.read_bytes())
    n = obj.header[2]
    assert n == ref["n"] == len(encoded)
    log = obj.records()
    x = log["raw"][:, 2:]
    repeats = (x[1:] == x[:-1]) & (x[1:] != 0) & (log["reset"][1:, None] == 0)
    assert np.array_equal(encoded, np.r_[False, repeats.any(1)])
    closed, big, pairs, confirms = obj.info
    assert closed and confirms == int(repeats.sum())
    logical = (
        big * BIG
        + (pairs * 2 + confirms) * TINY
        + n * (HEAD.size + PACKED.size + META.size)
        + 3 * TINY
        + 96
        + META.size
    )
    return k, dict(
        sha=reader.sha(path),
        n=n,
        thumbnails=sum(encoded),
        large=big,
        pairs=pairs,
        confirms=confirms,
        restarts=restarts,
        logical_writes=logical,
        cpu=clock,
        push=elapsed,
    )


def run(root):
    _, dense, journal = source(root)
    proto = read(dense / "gpu/protocol.json")["streams"]
    jobs = [
        (root, dense, journal, k, v, proto[k]["sha"])
        for k, v in read(journal / "metrics.json").items()
    ]
    (root / "states").mkdir()
    rows = {}
    with Pool(5) as pool:
        for k, r in pool.imap_unordered(replay, jobs):
            rows[k] = r
            write(root / "progress.json", dict(at=reader.now(), completed=len(rows)))
    totals = {k: sum(v[k] for v in rows.values()) for k in r if k != "sha"}
    assert len(rows) == 83 and totals["n"] == 340416
    write(root / "metrics.json", rows)
    write(
        root / "sealed.json",
        dict(
            design=DESIGN,
            size=BYTES,
            sha=reader.sha(root / "metrics.json"),
            totals=totals,
        ),
    )
    print(totals)


def verify(root):
    prev, _, _ = source(root)
    for d in [prev, root]:
        assert reader.sha(d / "metrics.json") == read(d / "sealed.json")["sha"]
    old = read(prev / "metrics.json")
    rows = read(root / "metrics.json")
    assert rows.keys() == old.keys() and len(old) == 83
    for k, v in rows.items():
        src = prev / "states" / (k + "_J")
        dst = root / "states" / k
        assert reader.sha(src) == old[k]["sha"]["J"] and reader.sha(dst) == v["sha"]
        left, right = src.read_bytes(), dst.read_bytes()
        assert left[:4] == b"DP1J" and right[:4] == b"LC1J"
        assert not any(left[-2 * TINY :]) and left[4 : -2 * TINY] == right[4:]
        assert (
            v["large"] == old[k]["full"]
            and v["pairs"] == old[k]["pairs"]
            and v["confirms"] == old[k]["confirm"]
        )
    write(
        root / "checked.json",
        dict(
            at=reader.now(),
            reference=reader.sha(prev / "sealed.json"),
            seal=reader.sha(root / "sealed.json"),
            matched=len(rows),
        ),
    )
    print("matched", len(rows))


if __name__ == "__main__":
    (run if sys.argv[1] == "write" else verify)(Path(sys.argv[2]))
