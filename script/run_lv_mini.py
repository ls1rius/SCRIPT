"""Write and round-trip all bounded thumbnail stores before answering any query."""

import sys, time, io
from pathlib import Path
from multiprocessing import Pool
from collections import Counter
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_local import sources, read, write, reader, tape, Local
from script_core.lv_mini import Mini, HEADER, COUNT, ROOM, SIZE, SHAPE, spread

DESIGN = "0ffe64c95104df6eb7eefd4b7e92ae0b4c516052950e3f135518476a19373cae"


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    local = ROOT / cfg["local"]
    assert reader.sha(local / "report.json") == cfg["local_sha"]
    return local, *sources(local)


def replay(args):
    root, local, dense, journal, k, ref, sha, prior = args
    path = dense / "gpu/shards/s0" / (k + ".npz")
    src = dense / "gpu/tapes" / k
    assert reader.sha(path) == ref["input"] and reader.sha(src) == sha
    s = Mini(k, (journal / "codebook.bin").read_bytes())
    mat = s.matrix()
    with np.load(path) as z:
        ts, x = z["ts"], z["keys"]
    clock = time.process_time()
    updates = 0
    qualities = {}
    with src.open("rb") as stream:
        for i, p in enumerate(tape(stream)):
            assert HEADER.unpack_from(p)[0] == ts[i]
            t = time.process_time()
            q = s.push(p, x[i], mat)
            updates += time.process_time() - t
            if q is not None:
                qualities[i] = q
    s.close()
    cpu = time.process_time() - clock
    assert s.header[2] == ref["n"] == len(ts) and s.info == (True, len(qualities))
    out = root / "states" / k
    out.write_bytes(s.encode())
    obj = Mini.restore(out.read_bytes())
    old = local / "states" / (k + ".F")
    assert reader.sha(old) == prior
    f = Local.restore(old.read_bytes())
    assert f.log[4:] == obj.log[4:]
    kept = spread(len(ts), COUNT)
    assert set(spread(len(ts), 152)) <= set(kept)
    lengths = []
    for i in kept:
        b = obj.evidence(i)
        stamp, n = HEADER.unpack_from(b)
        assert (
            stamp == ts[i] and b[ROOM:] == x[i].tobytes() and not any(b[8 + n : ROOM])
        )
        with Image.open(io.BytesIO(b[8 : 8 + n])) as im:
            im.load()
            assert im.size == SHAPE
        lengths.append(n)
    return k, dict(
        sha=reader.sha(out),
        cpu=cpu,
        updates=updates,
        n=len(ts),
        writes=len(qualities),
        jpeg=sum(lengths),
        quality=dict(Counter(qualities[i] for i in kept)),
    )


def main(root):
    local, dense, journal = inputs(root)
    (root / "states").mkdir()
    proto = read(dense / "gpu/protocol.json")["streams"]
    prior = read(local / "metrics.json")
    jobs = [
        (root, local, dense, journal, k, v, proto[k]["sha"], prior[k]["sha"]["F"])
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
