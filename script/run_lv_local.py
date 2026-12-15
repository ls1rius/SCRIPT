"""Rebuild the seven image policies on a shared sequential input and verify all records."""

from pathlib import Path
import sys, hashlib, time
from multiprocessing import Pool
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_journal import reader, read, write, BOOK_SHA, tape, fit
from script_core.lv_local import (
    Local,
    Journal,
    ARMS,
    ROOM,
    HEADER,
    SIZE,
    COUNT,
    slot,
    spread,
)

DESIGN = "9c95b454396a8b7b1ba7bf6ef6bade1f1b85ac0df7f62a08fd5fe44b6fad86f8"


def sources(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    dense, journal = [ROOT / cfg[x] for x in ("continuous", "journal")]
    for k, d in [("continuous", dense), ("journal", journal)]:
        assert reader.sha(d / "report.json") == cfg[k + "_sha"]
    assert reader.sha(journal / "codebook.bin") == BOOK_SHA
    return dense, journal


def replay(job):
    root, dense, journal, k, ref, tape_sha = job
    f = dense / "gpu/shards/s0" / (k + ".npz")
    src = dense / "gpu/tapes" / k
    assert reader.sha(f) == ref["input"] and reader.sha(src) == tape_sha
    with np.load(f) as z:
        ts, keys = z["ts"], z["keys"]
    book = (journal / "codebook.bin").read_bytes()
    stores = {a: Local(k, book, a) for a in ARMS}
    mat = stores["F"].matrix()
    hashes = []
    clock = time.process_time()
    for_cpu = 0.0
    with src.open("rb") as stream:
        for i, p in enumerate(tape(stream)):
            assert HEADER.unpack_from(p)[0] == ts[i]
            packet = fit(p, ROOM).ljust(ROOM, b"\0") + keys[i].tobytes()
            hashes.append(hashlib.sha256(packet).digest())
            start = time.process_time()
            for s in stores.values():
                s.push(packet, mat)
            for_cpu += time.process_time() - start
            if i % 8 == 7:
                assert len(set(s.images.header[2:] for s in stores.values())) == 1
    for s in stores.values():
        s.close()
    cpu = time.process_time() - clock
    assert len(hashes) == len(ts) == ref["n"]
    assert len(set(s.images.header[2:] for s in stores.values())) == 1
    path = journal / "states" / k
    assert reader.sha(path) == ref["sha"]
    old = Journal.restore(path.read_bytes())
    events = old.records()
    records = {}
    for a, s in stores.items():
        dest = root / "states" / (k + "." + a)
        dest.write_bytes(s.encode())
        state = Local.restore(dest.read_bytes())
        assert np.array_equal(state.records(), events)
        assert not any(state.images.data[slot(COUNT) :])
        blocks = []
        for j in range(COUNT):
            i, g, pos = state.images.info(j)
            assert i == 8 * g + pos and 0 <= pos < 8
            blocks.append(g)
            payload = state.images.payload(j)
            assert hashlib.sha256(payload).digest() == hashes[i]
            if a == "F":
                assert old.evidence(i) == payload
        assert sorted(blocks) == spread((len(ts) + 7) // 8, COUNT)
        records[a] = reader.sha(dest)
    _, _, n, g, w = stores["M"].images.header
    return k, dict(n=n, groups=g, writes=w, cpu=cpu, updates_cpu=for_cpu, sha=records)


def main(root):
    dense, journal = sources(root)
    (root / "states").mkdir()
    protocol = read(dense / "gpu/protocol.json")["streams"]
    jobs = [
        (root, dense, journal, k, ref, protocol[k]["sha"])
        for k, ref in read(journal / "metrics.json").items()
    ]
    meta = {}
    with Pool(6) as pool:
        for k, v in pool.imap_unordered(replay, jobs):
            meta[k] = v
            write(
                root / "progress.json",
                dict(at=reader.now(), completed=len(meta), planned=len(jobs)),
            )
            print(k, len(meta), flush=True)
    assert len(meta) == 83 and sum(x["n"] for x in meta.values()) == 340416
    write(root / "metrics.json", meta)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
