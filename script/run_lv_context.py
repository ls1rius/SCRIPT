"""Replay LVBench with a per-picture summary of its immediate temporal context."""

import sys, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_local import (
    sources,
    read,
    write,
    reader,
    tape,
    fit,
    HEADER,
    ROOM,
    COUNT,
)
from script_core.lv_context import Context, TOTAL, SIZE

DESIGN = "7593052716993114b1ca4eba92fd93af6356cdaf7f51e557dac0ca6f3d9ef58e"


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    local = ROOT / cfg["local"]
    assert reader.sha(local / "report.json") == cfg["sha"]
    return local, *sources(local)


def replay(args):
    root, dense, journal, k, ref, sha, prior = args
    path = dense / "gpu/shards/s0" / (k + ".npz")
    src = dense / "gpu/tapes" / k
    assert reader.sha(path) == ref["input"] and reader.sha(src) == sha
    s = Context(k, (journal / "codebook.bin").read_bytes())
    mat = s.matrix()
    with np.load(path) as z:
        ts, x = z["ts"], z["keys"]
    clock = time.process_time()
    update = 0
    with src.open("rb") as stream:
        for i, p in enumerate(tape(stream)):
            assert HEADER.unpack_from(p)[0] == ts[i]
            packet = fit(p, ROOM).ljust(ROOM, b"\0") + x[i].tobytes()
            t = time.process_time()
            s.push(packet, mat)
            update += time.process_time() - t
    t = time.process_time()
    s.close()
    update += time.process_time() - t
    cpu = time.process_time() - clock
    assert s.images.header[2] == ref["n"] == len(ts)
    out = root / "states" / k
    out.write_bytes(s.encode())
    b = out.read_bytes()
    import hashlib

    assert hashlib.sha256(b[:SIZE]).hexdigest() == prior
    obj = Context.restore(b)
    assert obj.encode() == b
    for j in range(COUNT):
        i, g, _ = obj.images.info(j)
        assert i == 8 * g
        other = x[i + 1 : i + 8]
        want = (other.astype(float).mean(0) if len(other) else x[i]) >= 0
        tag = np.frombuffer(b, np.uint8, count=96, offset=SIZE + 96 * j)
        assert np.array_equal(np.unpackbits(tag), want)
    return k, dict(
        sha=reader.sha(out),
        cpu=cpu,
        updates=update,
        n=len(ts),
        writes=s.images.header[-1],
    )


def main(root):
    local, dense, journal = inputs(root)
    (root / "states").mkdir()
    proto = read(dense / "gpu/protocol.json")["streams"]
    prior = read(local / "metrics.json")
    jobs = [
        (root, dense, journal, k, v, proto[k]["sha"], prior[k]["sha"]["F"])
        for k, v in read(journal / "metrics.json").items()
    ]
    meta = {}
    with Pool(6) as pool:
        for k, v in pool.imap_unordered(replay, jobs):
            meta[k] = v
            write(
                root / "progress.json",
                dict(at=reader.now(), completed=len(meta), planned=len(jobs)),
            )
    assert len(meta) == 83 and sum(v["n"] for v in meta.values()) == 340416
    write(root / "metrics.json", meta)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
