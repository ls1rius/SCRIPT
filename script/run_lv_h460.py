"""Run a single chronological writer without access to queries."""

from pathlib import Path
import sys, time
from multiprocessing import Pool
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_h4 import read, write, reader, inputs, source, tape
from script_core.lv_h460 import Wide, H4, HEADER, COUNT, spread

DESIGN = "74955d53944daf96aa37f14c2a3208f578f5f6e1d6aa3d326606fe5bc47d68c1"


def replay(job):
    root, k, dense, journal, meta, sha, hq, ref = job
    p = dense / "gpu/shards/s0" / (k + ".npz")
    path = dense / "gpu/tapes" / k
    assert reader.sha(p) == meta["input"] and reader.sha(path) == sha
    with np.load(p) as z:
        ts, x = z["ts"], z["keys"]
    w = Wide(k, (journal / "codebook.bin").read_bytes())
    matrix = w.matrix()
    resumes = writes = 0
    start = time.process_time()
    with path.open("rb") as stream:
        for i, packet in enumerate(tape(stream)):
            assert HEADER.unpack_from(packet)[0] == ts[i]
            writes += int(w.push(packet, x[i], matrix) is not None)
            if i % 503 == 459:
                w = Wide.restore(w.encode())
                resumes += 1
    assert i + 1 == meta["n"] == len(ts)
    w.close()
    dest = root / "states" / k
    dest.write_bytes(w.encode())
    cpu = time.process_time() - start
    w = Wide.restore(dest.read_bytes())
    assert w.info == (True, writes)
    anchor = hq / "states" / (k + ".C")
    assert reader.sha(anchor) == ref["C"]["sha"]
    h = H4.restore(anchor.read_bytes())
    assert w.log[4:] == h.log[4:]
    slots = {w.ordinal(j): bytes(w.slot(j)) for j in range(COUNT)}
    for j in range(384):
        assert slots[h.ordinal(j)] == bytes(h.slot(j))
    assert all(HEADER.unpack_from(v, 4)[0] == ts[i] for i, v in slots.items())
    return k, dict(
        sha=reader.sha(dest),
        cpu=cpu,
        writes=writes,
        resumes=resumes,
        n=len(ts),
        bytes=w.size,
    )


def sources(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    hq = ROOT / cfg["source"]
    assert (
        reader.sha(hq / "report.json")
        == cfg["sha"]
        == read(hq / "checked.json")["report"]
    )
    assert reader.sha(hq / "metrics.json") == read(hq / "report.json")["metrics"]
    bits = ROOT / read(hq / "design.json")["source"]
    assert reader.sha(bits / "report.json") == read(hq / "design.json")["sha"]
    rs = ROOT / read(bits / "design.json")["source"]
    return hq, bits, rs


def run(root):
    hq, bits, rs = sources(root)
    refs = read(hq / "metrics.json")
    _, mini, _, _ = source(rs)
    _, dense, journal = inputs(mini)
    proto = read(dense / "gpu/protocol.json")["streams"]
    jobs = [
        (root, k, dense, journal, v, proto[k]["sha"], hq, refs[k])
        for k, v in read(journal / "metrics.json").items()
    ]
    (root / "states").mkdir()
    rows = {}
    with Pool(6) as pool:
        for k, v in pool.imap_unordered(replay, jobs):
            rows[k] = v
            write(
                root / "progress.json",
                dict(at=reader.now(), completed=len(rows), planned=len(jobs)),
            )
    assert len(rows) == 83 and sum(v["n"] for v in rows.values()) == 340416
    write(root / "metrics.json", rows)
    totals = {
        k: sum(v[k] for v in rows.values()) for k in ("cpu", "writes", "resumes", "n")
    }
    write(
        root / "sealed.json",
        dict(design=DESIGN, metrics=reader.sha(root / "metrics.json"), totals=totals),
    )
    print(totals)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
