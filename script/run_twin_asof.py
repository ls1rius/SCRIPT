"""Write bounded 4Hz image and thumbnail logs on verified synchronous input."""

import sys, time, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_small import sources, read, write, reader, Ledger, frames
from script_core.twin_thumbs import COUNT, IDX, SIZE
from script_core.twin_asof import AsOf as Thumbs, ARMS
from script.run_twin_thumbs import inputs as base_inputs

DESIGN = "00f82abc736e129223801c872b58a3f7a9b1fab5353f8684103bb3813c151e5a"


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    base = ROOT / cfg["thumbs"]
    assert (
        reader.sha(base / "report.json") == cfg["sha"]
        and reader.sha(base / "records.json") == cfg["records"]
    )
    return base_inputs(base)


def replay(job):
    root, src, k, end, prior, digest, sha, book, model, core_sha = job
    cv2.setNumThreads(1)
    path = src / "gpu/videos" / k
    codes = src / "gpu/shards/s0" / (k + ".bin")
    assert reader.sha(path) == sha and reader.sha(codes) == digest
    ledger = Ledger(codes.read_bytes())
    stores = {a: Thumbs(k, a, book, model) for a in ARMS}
    tags = []
    update = {a: 0.0 for a in ARMS}
    resumes = 0
    resized = 0
    t0 = time.process_time()
    for i, (t, rgb) in enumerate(frames(path, end)):
        _, ts, _, act, key = ledger.at(i)
        assert ts == t < end
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420).tobytes()
        assert hashlib.sha256(image).hexdigest() == prior["fingerprints"][i]
        clock = time.process_time()
        thumb = cv2.cvtColor(
            cv2.resize(rgb, (56, 32), interpolation=cv2.INTER_AREA),
            cv2.COLOR_RGB2YUV_I420,
        ).tobytes()
        resized += time.process_time() - clock
        tags.append(hashlib.sha256(thumb).digest())
        for a, s in stores.items():
            clock = time.process_time()
            s.push(t, image, key, act, thumb)
            update[a] += time.process_time() - clock
            assert s.header[1] == (i + 1) // 4
            if i % 113 == 19:
                stores[a] = Thumbs.restore(s.encode())
                resumes += 1
    assert len(tags) == ledger.n
    hashes = {}
    for a, s in stores.items():
        clock = time.process_time()
        s.close()
        update[a] += time.process_time() - clock
        f = root / "states" / f"{k}_{a}.bin"
        f.write_bytes(s.encode())
        check = Thumbs.restore(f.read_bytes())
        assert check.header == (a, (ledger.n + 3) // 4)
        assert hashlib.sha256(check.core.data).hexdigest() == core_sha
        for j in range(min(COUNT, check.header[1])):
            assert (
                hashlib.sha256(check.buf(j)[IDX.size :]).digest()
                == tags[check.ordinal(j)]
            )
        hashes[a] = reader.sha(f)
    return k, dict(
        n=ledger.n,
        groups=(ledger.n + 3) // 4,
        cpu=time.process_time() - t0,
        updates=update,
        resized=resized,
        resumes=resumes,
        hashes=hashes,
    )


def main(root):
    small, edge, src = inputs(root)
    reference = read(small / "records.json")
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
            reference[k]["arms"]["P"]["sha"],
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
