"""Fresh one-pass update and independent confirmation of each retained auxiliary image."""

import sys, time, hashlib
from pathlib import Path
from multiprocessing import Pool
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_change_lazy import source, reader, read, write, tape
from script_core.lv_change_spare import Spare, SIZE, BYTES, HEADER, SCRATCH
from script_core.lv_change_pairs import encode

DESIGN = "2cca199dde222c04f2de1b3ee24ea80c056344ed426f71632dd7f5d625973330"


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    lazy = ROOT / cfg["source"]
    prior, dense, journal = source(lazy)
    assert reader.sha(lazy / "sealed.json") == cfg["seal"]
    assert reader.sha(prior / "prefix.json") == cfg["evidence"]
    assert reader.sha(lazy / "metrics.json") == read(lazy / "sealed.json")["sha"]
    assert read(lazy / "checked.json")["reference"] == reader.sha(prior / "sealed.json")
    return lazy, prior, dense, journal


def replay(job):
    root, lazy, dense, journal, k, ref, digest, expected = job
    src = dense / "gpu/tapes" / k
    vec = dense / "gpu/shards/s0" / (k + ".npz")
    assert reader.sha(src) == digest and reader.sha(vec) == ref["input"]
    with np.load(vec) as z:
        ts, keys = z["ts"], z["keys"]
    book = (journal / "codebook.bin").read_bytes()
    banks = {a: Spare(k, book, a) for a in "SX"}
    matrix = banks["S"].matrix()
    updates = []
    restarts = 0
    fingerprints = {}
    cost = {"S": 0.0, "X": 0.0}
    start = time.process_time()
    with src.open("rb") as stream:
        for i, p in enumerate(tape(stream)):
            assert HEADER.unpack_from(p)[0] == ts[i]
            added = {}
            for a, s in banks.items():
                t = time.process_time()
                added[a] = s.push(p, keys[i], matrix)
                cost[a] += time.process_time() - t
                if i % 509 == 177:
                    banks[a] = Spare.restore(s.encode())
                    restarts += 1
            assert added["S"] == added["X"]
            if added["S"]:
                updates.append(
                    dict(
                        i=i,
                        n=added["S"],
                        **{a: s.spare_ids() for a, s in banks.items()}
                    )
                )
            # Evaluation-only hash at arrival; no pixels available to the writer later.
            row = banks["S"].at(i)
            if (
                i
                and not row[-1]
                and any(
                    row[j + 6]
                    and row[j + 6] == row[j + 1] == banks["S"].at(i - 1)[j + 1]
                    for j in (2, 3, 4)
                )
            ):
                fingerprints[i] = hashlib.sha256(encode(p, keys[i], i)).digest()
    for s in banks.values():
        s.close()
    cpu = time.process_time() - start
    anchor = lazy / "states" / k
    assert reader.sha(anchor) == expected
    raw = anchor.read_bytes()
    hashes = {}
    for a, s in banks.items():
        p = root / "states" / (k + "_" + a)
        p.write_bytes(s.encode())
        hashes[a] = reader.sha(p)
        obj = Spare.restore(p.read_bytes())
        assert obj.encode()[4:BYTES] == raw[4:] and len(ts) == obj.header[2] == ref["n"]
        for j in (SCRATCH + 3, SCRATCH + 4):
            if HEADER.unpack_from(obj.slot(j), 4)[1]:
                assert (
                    hashlib.sha256(obj.slot(j)).digest() == fingerprints[obj.ordinal(j)]
                )
    return k, dict(
        sha=hashes,
        n=len(ts),
        cpu=cpu,
        push=cost,
        updates=updates,
        writes=sum(e["n"] for e in updates),
        resumes=restarts,
    )


def run(root):
    lazy, _, dense, journal = inputs(root)
    proto = read(dense / "gpu/protocol.json")["streams"]
    prior = read(lazy / "metrics.json")
    jobs = [
        (root, lazy, dense, journal, k, v, proto[k]["sha"], prior[k]["sha"])
        for k, v in read(journal / "metrics.json").items()
    ]
    (root / "states").mkdir()
    rows = {}
    with Pool(7) as pool:
        for k, r in pool.imap_unordered(replay, jobs):
            rows[k] = r
            write(root / "progress.json", dict(completed=len(rows), at=reader.now()))
    totals = {
        key: sum(v[key] for v in rows.values())
        for key in ("n", "cpu", "writes", "resumes")
    }
    assert len(rows) == 83 and totals["n"] == 340416
    write(root / "metrics.json", rows)
    write(
        root / "sealed.json",
        dict(
            design=DESIGN,
            size=SIZE,
            sha=reader.sha(root / "metrics.json"),
            totals=totals,
            updates={a: sum(v["push"][a] for v in rows.values()) for a in "SX"},
        ),
    )
    print(totals)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
