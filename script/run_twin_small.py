"""Verify prefix-optimal compression of change-focused queries on both cadences."""

from pathlib import Path
import sys, time, hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_phase import origin, reader, read, write, Ledger, frames
from script_core.twin_small import Small, SIZE, HEAD, BOOK, LOG

DESIGN = "2cfc07b3020a71aad55b2f80ac09c5de87d8de0d0549e789d268cbbcbb7e8068"
MODES = {"P": ("P", 4), "D": ("D", 4), "even": ("P", 2), "odd": ("P", 2)}


def sources(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    return origin(ROOT / cfg["source"])


def replay(job):
    root, src, k, end, prior, digest, sha, book, model = job
    cv2.setNumThreads(1)
    path = src / "gpu/videos" / k
    codes = src / "gpu/shards/s0" / (k + ".bin")
    assert reader.sha(path) == sha and reader.sha(codes) == digest
    ledger = Ledger(codes.read_bytes())
    stores = {a: Small(k, *v, book, model) for a, v in MODES.items()}
    peaks = {a: {} for a in MODES}
    updates = {a: 0.0 for a in MODES}
    resumed = 0
    t0 = time.process_time()
    for i, (t, rgb) in enumerate(frames(path, end)):
        _, ts, _, act, key = ledger.at(i)
        assert ts == t < end
        x = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420).tobytes()
        assert hashlib.sha256(x).hexdigest() == prior["fingerprints"][i]
        for a in ("P", "D", "odd" if i % 2 else "even"):
            s = stores[a]
            step = MODES[a][1]
            stride = 4 // step
            n = i // stride
            start = time.process_time()
            s.push(t, x, key, act)
            updates[a] += time.process_time() - start
            if n:
                prev = ledger.at(i - stride)[4]
                jump = sum((p ^ q).bit_count() for p, q in zip(key, prev))
                g = (n - 1) // step
                peaks[a][g] = max((jump, 1 - n), peaks[a].get(g, (-1, 0)))
                expect = sorted(peaks[a].values(), reverse=True)[:2]
                actual = sorted(
                    [(s.info(j)[2], -s.info(j)[3]) for j in s.slots()], reverse=True
                )
                assert actual == expect
                for j in s.slots():
                    idx, stamp, _, source = s.info(j)
                    assert (
                        idx == source + (a == "D")
                        and stamp == ledger.at(stride * idx + (a == "odd"))[1]
                    )
            if n % 97 == 17:
                stores[a] = Small.restore(s.data)
                resumed += 1
    assert i + 1 == ledger.n
    out = {}
    for a, s in stores.items():
        s.close()
        path = root / "states" / f"{k}_{a}.bin"
        path.write_bytes(s.data)
        obj = Small.restore(path.read_bytes())
        assert obj.data == s.data and obj.data[HEAD.size + BOOK : LOG] == model
        stride = 4 // MODES[a][1]
        for (idx, stamp, jump, source), b in obj.read():
            j = idx * stride + (a == "odd")
            assert hashlib.sha256(b).hexdigest() == prior["fingerprints"][j]
        out[a] = dict(
            sha=reader.sha(path), n=s.header[5], writes=s.header[6], update=updates[a]
        )
    return k, dict(arms=out, cpu=time.process_time() - t0, resumed=resumed)


def main(root):
    edge, src = sources(root)
    (root / "states").mkdir()
    frozen = read(src / "gpu/frozen_hashes.json")
    hashes = read(src / "gpu/shards/s0/hashes.json")
    prior = read(edge / "records.json")
    checks = read(src / "gpu/protocol.json")["checks"]
    cfg = read(src / "design.json")
    f = ROOT / cfg["actions"]
    assert reader.sha(f) == cfg["action_sha"] == read(f.with_suffix(".json"))["sha"]
    book = f.with_suffix(".json").read_bytes()
    model = np.load(f).astype("<f4").tobytes()
    jobs = [
        (
            root,
            src,
            k,
            c["end"],
            prior[k],
            hashes[k],
            frozen["videos/" + k],
            book,
            model,
        )
        for k, c in checks.items()
    ]
    data = {}
    with ProcessPoolExecutor(6) as pool:
        for k, v in pool.map(replay, jobs):
            data[k] = v
            write(
                root / "progress.json",
                dict(completed=len(data), planned=len(jobs), at=reader.now()),
            )
    assert len(data) == 284
    write(root / "records.json", data)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
