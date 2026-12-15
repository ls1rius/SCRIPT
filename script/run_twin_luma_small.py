"""Replay model-free change histories at 4Hz and both phases of 2Hz."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys, time, hashlib
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_luma import origin, reader, read, write, frames, Signal
from script_core.twin_luma_small import Luma, Y, SIZE, CAP

DESIGN = "c1adc71e85d2b8ae916e66d3861775b7258cdffea5752469032ecb6195c7303d"
MODES = {"four": (4, 0), "even": (2, 0), "odd": (2, 1)}


def inputs(root):
    cfg = read(root / "design.json")
    assert reader.sha(root / "design.json") == DESIGN
    lu = ROOT / cfg["source"]
    assert reader.sha(lu / "report.json") == cfg["sha"]
    assert reader.sha(lu / "sealed.json") == read(lu / "report.json")["seal"]
    assert reader.sha(lu / "records.json") == read(lu / "sealed.json")["sha"]
    edge, src = origin(lu)
    pt = ROOT / cfg["comparison"]
    assert reader.sha(pt / "ranks.json") == cfg["ranks"]
    return lu, edge, src, pt


def replay(job):
    root, lu, src, k, c, digest, prior, ref = job
    cv2.setNumThreads(1)
    path = src / "gpu/videos" / k
    assert reader.sha(path) == digest
    stores = {a: Luma(k, *v) for a, v in MODES.items()}
    cpu = {a: 0.0 for a in MODES}
    history = {a: [] for a in MODES}
    prev = {}
    peaks = {a: {} for a in MODES}
    resumed = 0
    begin = time.process_time()
    for i, (t, rgb) in enumerate(frames(path, c["end"])):
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420).tobytes()
        assert hashlib.sha256(image).hexdigest() == prior["fingerprints"][i]
        y = np.frombuffer(image, np.uint8, Y)
        for a in ("four", "odd" if i % 2 else "even"):
            s = stores[a]
            hz, phase = MODES[a]
            h = history[a]
            j = len(h)
            tick = time.process_time()
            s.push(t, image)
            cpu[a] += time.process_time() - tick
            jump = int(cv2.norm(y, prev[a], cv2.NORM_L1)) if j else 0
            prev[a] = y
            length = h[-1][-1] + 1 if j and jump < 24 * Y else 1
            h.append((t, jump, int(cv2.mean(y)[0] + 0.5), length))
            assert s.at(j) == h[-1]
            if j:
                g = (j - 1) // hz
                peaks[a][g] = max(peaks[a].get(g, (-1, 0)), (jump, 1 - j))
                assert sorted(peaks[a].values(), reverse=True)[:2] == sorted(
                    ((v, -o) for o, ts, v in s.winners()), reverse=True
                )
            if j % 101 == 13:
                stores[a] = Luma.restore(s.data)
                resumed += 1
    assert i + 1 == c["n"] == prior["n"]
    anchor = lu / "states" / (k + "_LL")
    assert reader.sha(anchor) == ref["sha"]
    old = Signal.restore(anchor.read_bytes()).read()
    top = sorted(sorted(old, key=lambda pair: -(pair[0][3] >> 32))[:2])
    out = {}
    for a, s in stores.items():
        s.close()
        path = root / "states" / (k + "_" + a)
        path.write_bytes(s.data)
        s = Luma.restore(path.read_bytes())
        hz, phase = MODES[a]
        h = history[a]
        assert len(h) <= CAP and s.header[5] == len(h)
        times = []
        ids = []
        for (j, t, jump), buf in s.read():
            o = j * (4 // hz) + phase
            assert hashlib.sha256(buf).hexdigest() == prior["fingerprints"][o]
            assert h[j][0] == t and h[j + 1][1] == jump
            ids.append(j)
            times.append(t)
        assert len(ids) == 2
        if a == "four":
            for (r, x), (q, z) in zip(top, s.read(), strict=True):
                assert r[:2] == q[:2] and r[3] >> 32 == q[2] and x == z
        starts = [i for i, v in enumerate(h) if v[3] == 1]
        supported = versions = 0
        for first, end in zip(starts, starts[1:] + [len(h)]):
            versions += int(any(first <= v < end for v in ids))
            for j in range(first, end):
                v = s.version(j)
                assert (
                    v["source"] == k
                    and v["inferred_start"] == first
                    and v["invalidated_at"] == (end if end < len(h) else None)
                )
                assert v["supports"] == [i for i in ids if first <= i <= j] and v[
                    "direct"
                ] == (j in ids)
                supported += bool(v["supports"])
        assert s.version() == s.version(len(h) - 1)
        out[a] = dict(
            sha=reader.sha(path),
            cpu=cpu[a],
            n=len(h),
            writes=s.header[6],
            runs=len(starts),
            supported_runs=versions,
            supported_times=supported,
            ids=ids,
            times=times,
        )
    return k, dict(arms=out, resumed=resumed, cpu=time.process_time() - begin)


def run(root):
    lu, edge, src, _ = inputs(root)
    refs = read(lu / "records.json")
    prior = read(edge / "records.json")
    frozen = read(src / "gpu/frozen_hashes.json")
    cfg = src / "gpu/protocol.json"
    assert reader.sha(cfg) == frozen["protocol.json"]
    jobs = [
        (root, lu, src, k, c, frozen["videos/" + k], prior[k], refs[k]["arms"]["LL"])
        for k, c in read(cfg)["checks"].items()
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
    write(root / "records.json", rows)
    costs = {
        a: {
            f: sum(r["arms"][a][f] for r in rows.values())
            for f in ("n", "cpu", "writes", "runs", "supported_runs", "supported_times")
        }
        for a in MODES
    }
    assert costs["four"]["n"] == 62556 == costs["even"]["n"] + costs["odd"]["n"]
    write(
        root / "sealed.json",
        dict(
            design=DESIGN,
            sha=reader.sha(root / "records.json"),
            size=SIZE,
            costs=costs,
            resumed=sum(r["resumed"] for r in rows.values()),
            cpu=sum(r["cpu"] for r in rows.values()),
        ),
    )
    print(costs)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
