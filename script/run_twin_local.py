"""Chronological paired peak retention with independent timestamp and pixel checks."""

from pathlib import Path
import sys, hashlib, time
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_luma_write import inputs, reader, read, write, frames, Y
from script_core.twin_linked import Linked, SIZE

from script_core.twin_local import Local, MODES, start, INFO
from script.run_twin_linked import sources

DESIGN = "fe8f34c959ee1ef69ca7ebcb53d1c94a5a8f35a2ecd1f1e36500a4e32e314313"


def replay(args):
    root, path, c, digest, ref = args
    cv2.setNumThreads(1)
    assert reader.sha(path) == digest
    stores = {a: Local(a) for a in MODES}
    trace = {a: [] for a in MODES}
    scores = []
    times = []
    resumes = 0
    cpu = dict.fromkeys(MODES, 0.0)
    for i, (t, rgb) in enumerate(frames(path, c["end"])):
        yuv = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420).tobytes()
        assert hashlib.sha256(yuv).hexdigest() == ref["fingerprints"][i]
        for a, x in stores.items():
            tic = time.process_time()
            w = x.push(t, yuv)
            cpu[a] += time.process_time() - tic
            if w is not None:
                trace[a].append(w)
        y = np.frombuffer(yuv, np.uint8, Y)
        if i:
            scores.append(int(cv2.norm(prev, y, cv2.NORM_L1)))
        prev = y
        times.append(t)
        if i % 103 == 22:
            stores = {a: Local.restore(x.data) for a, x in stores.items()}
            resumes += 1
    assert len(times) == c["n"] == ref["n"]
    arms = {}
    for a, x in stores.items():
        w = x.close()
        if w is not None:
            trace[a].append(w)
        dest = root / "states" / (path.name + "_" + a)
        dest.write_bytes(x.data)
        z = Local.restore(dest.read_bytes())
        assert len(trace[a]) == z.header[4] == (len(scores) + 15) // 16
        top = sorted(trace[a][:-1], key=lambda i: -scores[i])[:2] + trace[a][-1:]
        assert sorted(top) == sorted(z.info(j)[0] for j in range(0, 2 * len(top), 2))
        for j in range(2 * len(top)):
            i, t, _, v = z.info(j)
            assert scores[i - j % 2] == v and t == times[i]
            assert (
                hashlib.sha256(z.data[start(j) + INFO.size : start(j + 1)]).hexdigest()
                == ref["fingerprints"][i]
            )
        arms[a] = dict(
            commits=trace[a],
            top=sorted(top, key=lambda i: -scores[i]),
            copies=z.header[5],
            cpu=cpu[a],
            sha=reader.sha(dest),
        )
    return path.name, dict(n=len(times), resumes=resumes, arms=arms)


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    _, edge, src, _ = sources(ROOT / read(root / "design.json")["source"])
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
    recovery = root / "recover.json"
    if recovery.exists():
        from script.report_twin_local import schedules, Luma

        cfg = read(recovery)
        old = ROOT / cfg["prior"]
        small = ROOT / read(root / "design.json")["luma"]
        baseline = read(small / "records.json")
        remaining = []
        for job in jobs:
            k = job[1].name
            paths = {a: old / "states" / (k + "_" + a) for a in MODES}
            if not all(f.exists() for f in paths.values()):
                remaining.append(job)
                continue
            f = small / "states" / (k + "_four")
            assert reader.sha(f) == baseline[k]["arms"]["four"]["sha"]
            log = Luma.restore(f.read_bytes())
            n = log.header[5]
            scores = [log.at(i)[1] for i in range(1, n)]
            trace = schedules(scores)
            arms = {}
            for a, f in paths.items():
                assert reader.sha(f) == cfg["hashes"][f.name]
                z = Local.restore(f.read_bytes())
                assert z.header[:5] == (
                    a.encode(),
                    True,
                    n,
                    len(trace[a]),
                    len(trace[a]),
                )
                top = (
                    sorted(trace[a][:-1], key=lambda i: -scores[i])[:2] + trace[a][-1:]
                )
                assert sorted(top) == sorted(
                    z.info(j)[0] for j in range(0, 2 * len(top), 2)
                )
                for j in range(2 * len(top)):
                    i, t, _, v = z.info(j)
                    assert scores[i - j % 2] == v and t == log.at(i)[0]
                    assert (
                        hashlib.sha256(
                            z.data[start(j) + INFO.size : start(j + 1)]
                        ).hexdigest()
                        == prior[k]["fingerprints"][i]
                    )
                (root / "states" / f.name).write_bytes(z.data)
                arms[a] = dict(
                    commits=trace[a],
                    top=sorted(top, key=lambda i: -scores[i]),
                    copies=z.header[5],
                    cpu=None,
                    sha=reader.sha(f),
                )
            results[k] = dict(
                n=n, resumes=len(range(22, n, 103)), arms=arms, recovered=True
            )
        jobs = remaining
        print("recovered", len(results), "remaining", len(jobs), flush=True)
    with ProcessPoolExecutor(6) as pool:
        for k, v in pool.map(replay, jobs):
            results[k] = v
            write(root / "progress.json", dict(at=reader.now(), done=len(results)))
    assert len(results) == 284 and sum(v["n"] for v in results.values()) == 62556
    write(root / "sealed.json", dict(results=results, size=SIZE))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
