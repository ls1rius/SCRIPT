"""Chronological luma history, H4 readout parity and single-request checks."""

import sys, time, hashlib
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_h4 import reader, read, write, source, inputs, tape
from script_core.lv_luma_gate import Gate, Y, SIZE, HEADER, CAP

DESIGN = "0b33c29dbfe52898ad6caf1aaa8651661b1d806ab60fd099a9eea9b345e2e968"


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
    assert reader.sha(ROOT / cfg["prior"] / "request.json") == cfg["transfer"]
    bits = ROOT / read(hq / "design.json")["source"]
    assert reader.sha(bits / "report.json") == read(hq / "design.json")["sha"]
    rs = ROOT / read(bits / "design.json")["source"]
    _, mini, spec, _ = source(rs)
    _, dense, journal = inputs(mini)
    return hq, dense, journal, spec


def replay(job):
    root, k, dense, journal, meta, sha, anchor = job
    cv2.setNumThreads(1)
    path = dense / "gpu/tapes" / k
    vec = dense / "gpu/shards/s0" / (k + ".npz")
    assert reader.sha(path) == sha and reader.sha(vec) == meta["input"]
    with np.load(vec) as z:
        ts, x = z["ts"], z["keys"]
    g = Gate(k, (journal / "codebook.bin").read_bytes())
    matrix = g.core.matrix()
    resumes = writes = 0
    cost = 0.0
    begin = time.process_time()
    with path.open("rb") as f:
        for i, packet in enumerate(tape(f)):
            assert HEADER.unpack_from(packet)[0] == ts[i]
            t = time.process_time()
            q = g.push(packet, x[i], matrix)
            cost += time.process_time() - t
            writes += int(q is not None)
            rgb = (
                cv2.imdecode(
                    np.frombuffer(packet, np.uint8, offset=8), cv2.IMREAD_COLOR_RGB
                )
                if hasattr(cv2, "IMREAD_COLOR_RGB")
                else cv2.imdecode(
                    np.frombuffer(packet, np.uint8, offset=8), cv2.IMREAD_COLOR
                )[:, :, ::-1]
            )
            y = (
                cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420)
                .reshape(-1)[:Y]
                .astype(np.int16)
            )
            assert g.delta(i) == (int(np.abs(y - last).sum()) if i else 0)
            last = y
            if i % 503 == 283:
                g = Gate.restore(g.encode())
                resumes += 1
    g.close()
    assert i + 1 == len(ts) == meta["n"] <= CAP and g.core.info == (True, writes)
    dest = root / "states" / k
    dest.write_bytes(g.encode())
    g = Gate.restore(dest.read_bytes())
    assert (
        hashlib.sha256(g.core.encode()).hexdigest() == anchor["C"]["sha"]
        and writes == anchor["writes"]
    )
    return k, dict(
        n=len(ts),
        sha=reader.sha(dest),
        resumes=resumes,
        writes=writes,
        update=cost,
        cpu=time.process_time() - begin,
    )


def run(root):
    hq, dense, journal, _ = sources(root)
    refs = read(hq / "metrics.json")
    proto = read(dense / "gpu/protocol.json")["streams"]
    jobs = [
        (root, k, dense, journal, v, proto[k]["sha"], refs[k])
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
    totals = {
        f: sum(r[f] for r in rows.values())
        for f in ("n", "resumes", "writes", "update", "cpu")
    }
    assert len(rows) == 83 and totals["n"] == 340416 and totals["writes"] == 104453
    write(root / "metrics.json", rows)
    write(
        root / "sealed.json",
        dict(
            size=SIZE,
            design=DESIGN,
            sha=reader.sha(root / "metrics.json"),
            totals=totals,
        ),
    )
    print(totals)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
