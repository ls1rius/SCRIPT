"""One chronological pass, destination and block-first luma controls."""

import sys, time, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_luma_rank import inputs as baseline, read, reader, write
from script.run_twin_luma import origin, frames
from script_core.twin_luma_write import Point, Signal, SIZE, Y

DESIGN = "15a044a935daf5ba84cf4cf8074bdee9c7052c24b72946d8895c0bf0ae99172a"


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    old = ROOT / cfg["baseline"]
    assert reader.sha(old / "report.json") == cfg["sha"]
    assert reader.sha(old / "7b/frozen_hashes.json") == cfg["manifest"]
    assert read(old / "7b/control/queue_status.json")["state"] == "complete"
    reader.clean.verify(old / "7b")
    lu, _, meta = baseline(old)
    edge, src = origin(lu)
    return old, lu, edge, src, meta


def replay(job):
    root, src, lu, k, c, digest, prior, anchor = job
    cv2.setNumThreads(1)
    path = src / "gpu/videos" / k
    assert reader.sha(path) == digest
    out = {a: Point(a) for a in "DF"}
    costs = dict.fromkeys(out, 0.0)
    start = time.process_time()
    times = []
    scores = []
    resumes = 0
    for i, (t, rgb) in enumerate(frames(path, c["end"])):
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420).tobytes()
        assert hashlib.sha256(image).hexdigest() == prior["fingerprints"][i]
        for a, s in out.items():
            tick = time.process_time()
            s.push(t, image)
            costs[a] += time.process_time() - tick
            if i % 103 == 22:
                out[a] = Point.restore(s.data)
                resumes += 1
        times.append(t)
        y = np.frombuffer(image, np.uint8, Y)
        if i:
            scores.append(int(cv2.norm(last, y, cv2.NORM_L1)))
        last = y
    assert len(times) == c["n"] == prior["n"]
    bins = [range(lo, min(lo + 4, len(scores))) for lo in range(0, len(scores), 4)]
    chosen = [max(group, key=scores.__getitem__) for group in bins]
    peaks = sorted(sorted(chosen, key=lambda j: -scores[j])[:8])
    path = lu / "states" / (k + "_LL")
    assert reader.sha(path) == anchor["sha"]
    p = Signal.restore(path.read_bytes())
    assert [row[0] for row, buf in p.read()] == peaks
    arms = {"P": anchor["sha"]}
    for a, s in out.items():
        s.close()
        dest = root / "states" / (k + "_" + a)
        dest.write_bytes(s.data)
        restored = Point.restore(dest.read_bytes())
        assert restored.header[1:5] == p.header[1:5]
        assert restored.header[5] == p.header[5 if a == "D" else 3]
        for j, (r, b) in zip(peaks, restored.read(), strict=True):
            i = j + 1 if a == "D" else j // 4 * 4
            assert r == (i, times[i], j % 4, scores[j] * (2**32 + 1))
            assert hashlib.sha256(b).hexdigest() == prior["fingerprints"][i]
        arms[a] = reader.sha(dest)
    return k, dict(
        n=len(times),
        resumes=resumes,
        blocks=p.header[3],
        writes=p.header[4],
        copies=p.header[5],
        sha=arms,
        update=costs,
        cpu=time.process_time() - start,
    )


def run(root):
    old, lu, edge, src, _ = inputs(root)
    frozen = read(src / "gpu/frozen_hashes.json")
    assert reader.sha(src / "gpu/protocol.json") == frozen["protocol.json"]
    checks = read(src / "gpu/protocol.json")["checks"]
    refs = read(lu / "records.json")
    prior = read(edge / "records.json")
    jobs = [
        (root, src, lu, k, c, frozen["videos/" + k], prior[k], refs[k]["arms"]["LL"])
        for k, c in checks.items()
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
    assert len(rows) == 284
    totals = {
        f: sum(v[f] for v in rows.values())
        for f in ["n", "resumes", "blocks", "writes", "copies", "cpu"]
    }
    assert totals["n"] == 62556 and totals["writes"] == 5480
    costs = {a: sum(v["update"][a] for v in rows.values()) for a in "DF"}
    write(root / "records.json", rows)
    write(
        root / "sealed.json",
        dict(
            design=DESIGN,
            records=reader.sha(root / "records.json"),
            size=SIZE,
            totals=totals,
            updates=costs,
        ),
    )
    print(totals, costs)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
