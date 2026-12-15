"""Six stores share a single synchronous packet transform for the replay."""

from pathlib import Path
import sys, time, hashlib
from multiprocessing import Pool
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_mini import inputs as prior_inputs, reader, read, write, tape, Mini
from script_core.lv_mini import thumbnail, HEADER, ROOM
from script_core.lv_asof import AsOf, ARMS, LIVE, SIZE

DESIGN = "101a2c58303e4f6a3d111a05cfa6687e3def62483e2deb92d3ca252145bb5e0d"


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    mini = ROOT / cfg["mini"]
    assert reader.sha(mini / "report.json") == cfg["sha"]
    _, dense, journal = prior_inputs(mini)
    return mini, dense, journal


def replay(job):
    root, mini, dense, journal, k, ref, sha, prior = job
    p = dense / "gpu/shards/s0" / (k + ".npz")
    src = dense / "gpu/tapes" / k
    assert reader.sha(p) == ref["input"] and reader.sha(src) == sha
    with np.load(p) as z:
        ts, x = z["ts"], z["keys"]
    book = (journal / "codebook.bin").read_bytes()
    states = {a: AsOf(k, book, a) for a in ARMS}
    mat = states["AT"].matrix()
    updates = {a: 0.0 for a in ARMS}
    resized = 0.0
    tags = []
    resumed = 0
    t0 = time.process_time()
    with src.open("rb") as stream:
        for i, p in enumerate(tape(stream)):
            assert HEADER.unpack_from(p)[0] == ts[i]
            t = time.process_time()
            image, _ = thumbnail(p)
            resized += time.process_time() - t
            tags.append(hashlib.sha256(image).digest())
            for a, s in states.items():
                t = time.process_time()
                s.push(image, x[i], mat)
                updates[a] += time.process_time() - t
                assert s.info == (False, (i + 1) // 4)
                if i % 547 == 53:
                    states[a] = AsOf.restore(s.encode())
                    resumed += 1
    assert len(tags) == len(ts) == ref["n"]
    old = mini / "states" / k
    assert reader.sha(old) == prior["sha"]
    old = Mini.restore(old.read_bytes())
    hashes = {}
    for a, s in states.items():
        t = time.process_time()
        s.close()
        updates[a] += time.process_time() - t
        f = root / "states" / (k + "." + a)
        f.write_bytes(s.encode())
        check = AsOf.restore(f.read_bytes())
        assert check.info == (True, (len(ts) + 3) // 4)
        assert check.log[4:] == old.log[4:]
        assert len(check.sites()) == LIVE
        for j, idx in enumerate(check.sites()):
            b = check.slot(j)[4:]
            assert (
                hashlib.sha256(b[:ROOM]).digest() == tags[idx]
                and x[idx].tobytes() == b[ROOM:]
            )
        hashes[a] = reader.sha(f)
    return k, dict(
        sha=hashes,
        cpu=time.process_time() - t0,
        update=updates,
        resize=resized,
        resumed=resumed,
        n=len(ts),
        writes=(len(ts) + 3) // 4,
    )


def main(root):
    mini, dense, journal = inputs(root)
    (root / "states").mkdir()
    prior = read(mini / "metrics.json")
    proto = read(dense / "gpu/protocol.json")["streams"]
    jobs = [
        (root, mini, dense, journal, k, v, proto[k]["sha"], prior[k])
        for k, v in read(journal / "metrics.json").items()
    ]
    data = {}
    with Pool(6) as pool:
        for k, v in pool.imap_unordered(replay, jobs):
            data[k] = v
            write(
                root / "progress.json",
                dict(at=reader.now(), completed=len(data), planned=len(jobs)),
            )
    assert len(data) == 83 and sum(v["n"] for v in data.values()) == 340416
    write(root / "metrics.json", data)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
