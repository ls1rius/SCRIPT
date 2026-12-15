"""Paired phase replay. Both independent 2Hz streams share one pass through the source."""

import sys, hashlib, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_victim import reader, read, write, sources, Ledger, frames, ARMS
from script_core.twin_phase import Phase

DESIGN = "034b862b8bb6ee6687086fbb45a3d737fed89a36842cc0c6ab10c7a7cea1ce4f"


def origin(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    victim = ROOT / cfg["victim"]
    assert reader.sha(victim / "report.json") == cfg["sha"]
    return sources(victim)


def replay(job):
    dest, src, k, end, prior, digest, sha = job
    cv2.setNumThreads(1)
    path = src / "gpu/videos" / k
    codes = src / "gpu/shards/s0" / (k + ".bin")
    assert reader.sha(path) == sha and reader.sha(codes) == digest
    ledger = Ledger(codes.read_bytes())
    assert ledger.n == prior["n"]
    stores = [{a: Phase(a) for a in ARMS} for p in range(2)]
    t0 = time.process_time()
    update = 0
    for i, (t, rgb) in enumerate(frames(path, end)):
        key = ledger.at(i)
        assert key[1] == t < end
        x = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420).tobytes()
        assert hashlib.sha256(x).hexdigest() == prior["fingerprints"][i]
        arm = stores[i % 2]
        tick = time.process_time()
        for s in arm.values():
            s.push(t, x, key[-1])
        update += time.process_time() - tick
        assert len({s.header for s in arm.values()}) == 1
    assert i + 1 == ledger.n
    records = []
    for p, arm in enumerate(stores):
        hashes = {}
        for a, s in arm.items():
            s.close()
            f = dest / f"{k}_{p}{a}.bin"
            f.write_bytes(s.encode())
            hashes[a] = reader.sha(f)
            rows = Phase.restore(f.read_bytes()).read()
            assert len(rows) == 8
            for (idx, ts, _, _), image in rows:
                j = 2 * idx + p
                assert (
                    ledger.at(j)[1] == ts
                    and hashlib.sha256(image).hexdigest() == prior["fingerprints"][j]
                )
        assert len({s.header for s in arm.values()}) == 1
        _, _, n, g, w, c, _ = arm["P"].header
        records.append(dict(n=n, groups=g, writes=w, copies=c, sha=hashes))
    return k, dict(phases=records, cpu=time.process_time() - t0, update=update)


def main(root):
    edge, src = origin(root)
    dest = root / "states"
    dest.mkdir()
    frozen = read(src / "gpu/frozen_hashes.json")
    hashes = read(src / "gpu/shards/s0/hashes.json")
    prior = read(edge / "records.json")
    checks = read(src / "gpu/protocol.json")["checks"]
    jobs = [
        (dest, src, k, c["end"], prior[k], hashes[k], frozen["videos/" + k])
        for k, c in checks.items()
    ]
    records = {}
    with ProcessPoolExecutor(6) as pool:
        for k, v in pool.map(replay, jobs):
            records[k] = v
            write(
                root / "progress.json",
                dict(at=reader.now(), completed=len(records), planned=len(jobs)),
            )
    assert (
        len(records) == 284
        and sum(x["n"] for v in records.values() for x in v["phases"]) == 62556
    )
    write(root / "records.json", records)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
