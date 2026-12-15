"""Fresh causal replay. Check retained images only against separate evaluation data."""

import sys, time, io
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_mini import inputs as base, read, reader, write, tape, Mini
from script.run_lv_linked import load
from script_core.lv_mixed import Mixed, COUNT, FULL, HEADER, SIZE, ROOM, LARGE, spread

DESIGN = "c17cbd720880b60617d5a70d81fcce55a4b41321841e1102fc5f044bfe0a2406"


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    mini = ROOT / cfg["mini"]
    assert reader.sha(mini / "design.json") == cfg["design"]
    qa = ROOT / cfg["reference"]
    assert reader.sha(qa / "report.json") == cfg["sha"]
    _, dense, journal = base(mini)
    return mini, dense, journal, qa


def replay(job):
    root, mini, dense, journal, k, ref, sha, prior = job
    path = dense / "gpu/shards/s0" / (k + ".npz")
    src = dense / "gpu/tapes" / k
    assert reader.sha(path) == ref["input"] and reader.sha(src) == sha
    obj = Mixed(k, (journal / "codebook.bin").read_bytes())
    mat = obj.matrix()
    with np.load(path) as z:
        ts, x = z["ts"], z["keys"]
    start = time.process_time()
    updates = 0
    resumes = 0
    with src.open("rb") as stream:
        for i, p in enumerate(tape(stream)):
            assert HEADER.unpack_from(p)[0] == ts[i]
            tick = time.process_time()
            obj.push(p, x[i], mat)
            updates += time.process_time() - tick
            if i % 509 == 177:
                obj = Mixed.restore(obj.encode())
                resumes += 1
    obj.close()
    cpu = time.process_time() - start
    n = obj.header[2]
    assert n == ref["n"] == len(ts)
    saved = root / "states" / k
    saved.write_bytes(obj.encode())
    obj = Mixed.restore(saved.read_bytes())
    old = mini / "states" / k
    assert reader.sha(old) == prior
    small = Mini.restore(old.read_bytes())
    anchor = load(journal, k)
    assert obj.log[4:] == small.log[4:]
    full = set(spread(n, FULL))
    jpeg = 0
    for i in spread(n, COUNT):
        b = obj.evidence(i)
        ms, length = HEADER.unpack_from(b)
        room = LARGE if i in full else ROOM
        assert (
            ms == ts[i] and b[room:] == x[i].tobytes() and not any(b[8 + length : room])
        )
        if i in full:
            assert b == anchor.evidence(i)
        with Image.open(io.BytesIO(b[8 : 8 + length])) as im:
            im.load()
            assert im.size == ((336, 196) if i in full else (144, 84))
        jpeg += length
    _, w, s, d = obj.info
    return k, dict(
        sha=reader.sha(saved),
        n=n,
        cpu=cpu,
        update=updates,
        resumes=resumes,
        jpeg=jpeg,
        full=w,
        small=s,
        demoted=d,
    )


def run(root):
    mini, dense, journal, _ = inputs(root)
    proto = read(dense / "gpu/protocol.json")["streams"]
    prior = read(mini / "metrics.json")
    jobs = [
        (root, mini, dense, journal, k, v, proto[k]["sha"], prior[k]["sha"])
        for k, v in read(journal / "metrics.json").items()
    ]
    (root / "states").mkdir()
    rows = {}
    with Pool(6) as pool:
        for k, v in pool.imap_unordered(replay, jobs):
            rows[k] = v
            write(root / "progress.json", dict(completed=len(rows), at=reader.now()))
    totals = {a: sum(r[a] for r in rows.values()) for a in v if a != "sha"}
    assert len(rows) == 83 and totals["n"] == 340416
    write(root / "metrics.json", rows)
    write(
        root / "sealed.json",
        dict(
            design=DESIGN,
            size=SIZE,
            sha=reader.sha(root / "metrics.json"),
            totals=totals,
        ),
    )
    print(totals)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
