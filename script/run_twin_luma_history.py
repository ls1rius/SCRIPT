"""One chronological pass per branch, six independently bounded states."""

import sys, time, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_luma_small import inputs as base, reader, read, write, frames
from script_core.twin_luma_history import History, ARMS, SIZE, COUNT, IDX

DESIGN = "defef1c726103aa22a4b4a21f1f9151e66f4cc3118861bfd85a276c169f633d3"


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    small = ROOT / cfg["core"]
    assert reader.sha(small / "report.json") == cfg["core_sha"]
    assert reader.sha(small / "sealed.json") == read(small / "report.json")["seal"]
    assert reader.sha(small / "records.json") == read(small / "sealed.json")["sha"]
    _, edge, src, _ = base(small)
    return small, edge, src


def replay(job):
    root, src, k, check, digest, prior, expected = job
    cv2.setNumThreads(1)
    path = src / "gpu/videos" / k
    assert reader.sha(path) == digest
    stores = {a: History(k, a) for a in ARMS}
    cpu = dict.fromkeys(ARMS, 0.0)
    resized = 0.0
    resumes = 0
    marks = []
    begin = time.process_time()
    for i, (t, rgb) in enumerate(frames(path, check["end"])):
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420).tobytes()
        assert hashlib.sha256(img).hexdigest() == prior["fingerprints"][i]
        t0 = time.process_time()
        thumb = cv2.cvtColor(
            cv2.resize(rgb, (56, 32), interpolation=cv2.INTER_AREA),
            cv2.COLOR_RGB2YUV_I420,
        ).tobytes()
        resized += time.process_time() - t0
        marks.append(hashlib.sha256(thumb).digest())
        for a, s in stores.items():
            t0 = time.process_time()
            s.push(t, img, thumb)
            cpu[a] += time.process_time() - t0
            assert s.header == (a, (i + 1) // 4)
            if i % 113 == 18:
                stores[a] = History.restore(s.encode())
                resumes += 1
    assert i + 1 == check["n"] == prior["n"]
    out = {}
    for a, s in stores.items():
        t0 = time.process_time()
        s.close()
        cpu[a] += time.process_time() - t0
        path = root / "states" / (k + "_" + a)
        path.write_bytes(s.encode())
        s = History.restore(path.read_bytes())
        assert hashlib.sha256(s.core.data).hexdigest() == expected
        assert s.header == (a, (i + 4) // 4)
        for j, v in enumerate(s.sites()):
            assert hashlib.sha256(s.buf(j)[IDX.size :]).digest() == marks[v]
        out[a] = dict(sha=reader.sha(path), cpu=cpu[a], retained=len(s.sites()))
    return k, dict(
        n=i + 1,
        writes=(i + 4) // 4,
        arms=out,
        resized=resized,
        resumes=resumes,
        cpu=time.process_time() - begin,
    )


def run(root):
    small, edge, src = inputs(root)
    prior = read(edge / "records.json")
    refs = read(small / "records.json")
    frozen = read(src / "gpu/frozen_hashes.json")
    assert reader.sha(src / "gpu/protocol.json") == frozen["protocol.json"]
    jobs = [
        (
            root,
            src,
            k,
            c,
            frozen["videos/" + k],
            prior[k],
            refs[k]["arms"]["four"]["sha"],
        )
        for k, c in read(src / "gpu/protocol.json")["checks"].items()
    ]
    (root / "states").mkdir()
    rows = {}
    with ProcessPoolExecutor(6) as pool:
        for k, v in pool.map(replay, jobs):
            rows[k] = v
            write(
                root / "progress.json",
                dict(at=reader.now(), completed=len(rows), planned=len(jobs)),
            )
    assert len(rows) == 284 and sum(v["n"] for v in rows.values()) == 62556
    write(root / "records.json", rows)
    totals = {
        f: sum(v[f] for v in rows.values())
        for f in ("writes", "resumes", "n", "cpu", "resized")
    }
    costs = {a: sum(v["arms"][a]["cpu"] for v in rows.values()) for a in ARMS}
    write(
        root / "sealed.json",
        dict(
            design=DESIGN,
            records=reader.sha(root / "records.json"),
            size=SIZE,
            totals=totals,
            costs=costs,
        ),
    )
    print(totals, costs)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
