"""Chronological paired peak retention with independent timestamp and pixel checks."""

from pathlib import Path
import sys, hashlib, time
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_luma_write import inputs, reader, read, write, frames, Y
from script_core.twin_linked import Linked, SIZE

DESIGN = "50bfc470b0cbd9f388aeddcd1b589335482fbdf2eaf358889e4822f251a13980"


def sources(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    tw = ROOT / cfg["prior"]
    assert (
        reader.sha(tw / "report.json") == cfg["report"]
        and reader.sha(tw / "7b/frozen_hashes.json") == cfg["manifest"]
    )
    reader.clean.verify(tw / "7b")
    _, _, edge, src, meta = inputs(tw)
    return tw, edge, src, meta


def replay(args):
    root, path, c, digest, ref = args
    cv2.setNumThreads(1)
    assert reader.sha(path) == digest
    x = Linked()
    scores = []
    times = []
    resumes = 0
    cpu = 0.0
    for i, (t, rgb) in enumerate(frames(path, c["end"])):
        yuv = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420).tobytes()
        assert hashlib.sha256(yuv).hexdigest() == ref["fingerprints"][i]
        tic = time.process_time()
        x.push(t, yuv)
        cpu += time.process_time() - tic
        y = np.frombuffer(yuv, np.uint8, Y)
        if i:
            scores.append(int(cv2.norm(prev, y, cv2.NORM_L1)))
        prev = y
        times.append(t)
        if i % 103 == 22:
            x = Linked.restore(x.data)
            resumes += 1
    assert len(times) == c["n"] == ref["n"] == x.header[2]
    x.close()
    dest = root / "states" / path.name
    dest.write_bytes(x.data)
    obj = Linked.restore(dest.read_bytes())
    peaks = [
        max(range(i, min(i + 4, len(scores))), key=scores.__getitem__)
        for i in range(0, len(scores), 4)
    ]
    order = sorted(peaks, key=lambda i: -scores[i])[:3]
    assert sorted([obj.info(j)[0] for j in (0, 2, 4)]) == sorted(order)
    from script_core.twin_linked import start, INFO

    for j in range(6):
        i, t, phase, score = obj.info(j)
        assert score == scores[i - j % 2] and t == times[i] and phase == i % 4
        assert (
            hashlib.sha256(obj.data[start(j) + INFO.size : start(j + 1)]).hexdigest()
            == ref["fingerprints"][i]
        )
    return path.name, dict(
        n=len(times),
        peaks=order,
        scores=[scores[i] for i in order],
        cost=cpu,
        resumes=resumes,
        writes=obj.header[4],
        copies=obj.header[5],
        sha=reader.sha(dest),
    )


def run(root):
    _, edge, src, _ = sources(root)
    gpu = src / "gpu"
    manifest = read(gpu / "frozen_hashes.json")
    assert reader.sha(gpu / "protocol.json") == manifest["protocol.json"]
    prior = read(edge / "records.json")
    jobs = [
        (root, gpu / "videos" / k, c, manifest["videos/" + k], prior[k])
        for k, c in read(gpu / "protocol.json")["checks"].items()
    ]
    (root / "states").mkdir()
    results = {}
    with ProcessPoolExecutor(6) as pool:
        for k, v in pool.map(replay, jobs):
            results[k] = v
            write(root / "progress.json", dict(at=reader.now(), done=len(results)))
    assert len(results) == 284 and sum(v["n"] for v in results.values()) == 62556
    write(root / "sealed.json", dict(results=results, size=SIZE))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
