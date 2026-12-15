"""Matched online writes. The independent transition audit runs only after sealing."""

from pathlib import Path
import sys, time, hashlib
from multiprocessing import Pool
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_mixed import inputs as base, read, write, reader, tape, Mixed
from script_core.lv_change_pairs import (
    Paired,
    ARMS,
    FULL,
    PAIRS,
    change,
    encode,
    fit,
    LARGE,
    HEADER,
    SIZE,
)
from script.report_lv_transition import transitions

DESIGN = "7eeedb95a31d07bd2398109b9ca13632ad8b13d5241c7fad0ba18c97445eadb1"


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    mix = ROOT / cfg["source"]
    assert reader.sha(mix / "sealed.json") == cfg["sha"]
    assert reader.sha(mix / "metrics.json") == read(mix / "sealed.json")["sha"]
    assert reader.sha(ROOT / cfg["transition"] / "report.json") == cfg["observed"]
    _, dense, journal, _ = base(mix)
    return mix, dense, journal


def replay(args):
    root, mix, dense, journal, k, ref, sha, prior = args
    path = dense / "gpu/shards/s0" / (k + ".npz")
    src = dense / "gpu/tapes" / k
    assert reader.sha(path) == ref["input"] and reader.sha(src) == sha
    book = (journal / "codebook.bin").read_bytes()
    out = {a: Paired(k, book, a) for a in ARMS}
    mat = out["H"].matrix()
    with np.load(path) as z:
        ts, x = z["ts"], z["keys"]
    fingerprints = []
    timers = dict.fromkeys(ARMS, 0.0)
    codec = 0.0
    resumes = 0
    start = time.process_time()
    with src.open("rb") as stream:
        for i, p in enumerate(tape(stream)):
            assert HEADER.unpack_from(p)[0] == ts[i]
            tick = time.process_time()
            small = encode(p, x[i], i)
            big = (
                fit(p, LARGE).ljust(LARGE, b"\0") + x[i].tobytes()
                if change(i, FULL) is not None
                else None
            )
            codec += time.process_time() - tick
            fingerprints.append(hashlib.sha256(small).digest())
            for a, s in out.items():
                t = time.process_time()
                s.push(p, x[i], mat, small=small, large=big)
                timers[a] += time.process_time() - t
                if i % 509 == 177:
                    out[a] = Paired.restore(s.encode())
                    resumes += 1
    for s in out.values():
        s.close()
    cpu = time.process_time() - start
    assert reader.sha(mix / "states" / k) == prior
    anchor = Mixed.restore((mix / "states" / k).read_bytes())
    assert len(ts) == len(fingerprints) == anchor.header[2]
    events = sorted(transitions(anchor), key=lambda e: e[1])
    first = {}
    for field, i, old, _, _ in events:
        first.setdefault(i, max(old))
    ids = list(first)
    hashes = {}
    assert len(set(s.info for s in out.values())) == 1
    for a, s in out.items():
        path = root / "states" / (k + "_" + a)
        path.write_bytes(s.encode())
        hashes[a] = reader.sha(path)
        obj = Paired.restore(path.read_bytes())
        assert obj.log[4:] == anchor.log[4:] and obj.info[2] == len(ids)
        for j in range(FULL):
            assert obj.slot(j) == anchor.slot(j)
        for j in range(max(0, len(ids) - PAIRS), len(ids)):
            i = ids[j]
            prev = {"H": first[i], "T": i - 2, "R": i - 1}[a]
            for slot, v in enumerate((prev, i), FULL + 2 * (j % PAIRS)):
                assert (
                    obj.ordinal(slot) == v
                    and hashlib.sha256(obj.slot(slot)).digest() == fingerprints[v]
                )
    _, w, pairs, confirm = out["H"].info
    return k, dict(
        sha=hashes,
        cpu=cpu,
        codec=codec,
        timers=timers,
        resumes=resumes,
        n=len(ts),
        events=len(events),
        pairs=pairs,
        full=w,
        confirm=confirm,
    )


def run(root):
    mix, dense, journal = inputs(root)
    proto = read(dense / "gpu/protocol.json")["streams"]
    prior = read(mix / "metrics.json")
    jobs = [
        (root, mix, dense, journal, k, v, proto[k]["sha"], prior[k]["sha"])
        for k, v in read(journal / "metrics.json").items()
    ]
    (root / "states").mkdir()
    rows = {}
    with Pool(6) as pool:
        for k, v in pool.imap_unordered(replay, jobs):
            rows[k] = v
            write(root / "progress.json", dict(completed=len(rows), at=reader.now()))
    totals = {
        a: sum(r[a] for r in rows.values()) for a in v if a not in ("sha", "timers")
    }
    assert (
        len(rows) == 83
        and totals["n"] == 340416
        and totals["pairs"] == 6535
        and totals["events"] == 6866
    )
    write(root / "metrics.json", rows)
    write(
        root / "sealed.json",
        dict(
            design=DESIGN,
            size=SIZE,
            sha=reader.sha(root / "metrics.json"),
            totals=totals,
            updates={a: sum(r["timers"][a] for r in rows.values()) for a in ARMS},
        ),
    )
    print(totals)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
