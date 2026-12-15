"""Edge transfer on fixed admitted LVBench streams."""

import sys, time, hashlib
from pathlib import Path
from multiprocessing import Pool
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_eviction_quarter import read, write, reader, fit, tape, admit, inference
from script_core.lv_edge import Store, SIZE, ARMS, COUNT, HEAD, HEADER, ROOM, spread

DESIGN = "134ffd153bece78b9358b06f5219a633b375cbd72ece561725af9a7d624183b3"


def replay(job, *, continuous=False):
    root, src, k, digest = job
    f = src / "gpu/shards/s0" / (k + ".npz")
    assert reader.sha(f) == digest
    with np.load(f) as z:
        keys, ts = z["keys"], z["ts"]
        idx = np.arange(len(ts)) if continuous else z["idx"]
    writers = {a: Store(a) for a in ARMS}
    hashes = []
    t = time.process_time()
    with (src / "gpu/tapes" / k).open("rb") as stream:
        for i, p in enumerate(tape(stream)):
            if not continuous and not admit(i):
                continue
            j = len(hashes)
            assert idx[j] == i and HEADER.unpack_from(p)[0] == ts[j]
            packet = fit(p, ROOM).ljust(ROOM, b"\0") + keys[j].tobytes()
            hashes.append(hashlib.sha256(packet).digest())
            for s in writers.values():
                s.push(packet)
    for s in writers.values():
        s.close()
    cpu = time.process_time() - t
    assert (
        len(hashes) == len(idx)
        and len(set(s.header[3:] for a, s in writers.items() if a != "U")) == 1
    )
    delta = np.count_nonzero((keys[:-1] >= 0) != (keys[1:] >= 0), axis=1)
    grouped = np.pad(delta, (0, (-len(delta)) % 4), constant_values=-1).reshape(-1, 4)
    peak = grouped.argmax(1) + np.arange(len(grouped)) * 4
    chosen = np.sort(np.argsort(-delta[peak], kind="stable")[:COUNT])
    best = peak[chosen]
    data = {}
    for a, s in writers.items():
        path = root / "states" / (k + "." + a)
        path.write_bytes(s.data)
        ids = {
            "P": best,
            "D": best + 1,
            "F": 4 * chosen,
            "U": spread(len(keys), COUNT),
        }[a]
        rows = Store.read(path.read_bytes())
        for j, ((i, b, d), packet) in enumerate(rows):
            assert i == ids[j] and hashlib.sha256(packet).digest() == hashes[i]
            if a != "U":
                assert b == best[j] and d == delta[b]
        data[a] = dict(sha=reader.sha(path), commits=s.header[3], writes=s.header[4])
    return k, dict(arms=data, cpu=cpu, n=len(idx), gaps=np.diff(ts).tolist())


def report(root, cfg, src, meta, *, design=DESIGN):
    ref = {r["uid"]: r for r in read(ROOT / cfg["history"] / "nearest.json")["rows"]}
    labels = {r["uid"]: r["interval"] for r in read(ROOT / cfg["labels"])["rows"]}
    rows = []
    elapsed = 0
    for k, v in meta.items():
        with np.load(src / "gpu/shards/s0" / (k + ".npz")) as z:
            text, uids = z["text"], z["uids"].tolist()
        answers = {}
        for a in ARMS:
            path = root / "states" / (k + "." + a)
            assert reader.sha(path) == v["arms"][a]["sha"]
            buf = path.read_bytes()
            t = time.process_time()
            seq = Store.read(buf)
            stamps = np.array([HEADER.unpack_from(p)[0] for _, p in seq]) / 1000
            mat = np.stack(
                [np.frombuffer(p, np.int8, offset=ROOM) for _, p in seq]
            ).astype(np.float32)
            assert np.all(np.diff(stamps) > 0) and np.all(
                np.linalg.norm(mat, axis=1) > 0
            )
            chosen = np.argsort(
                -(text @ (mat / np.linalg.norm(mat, axis=1, keepdims=True)).T),
                kind="stable",
            )[:, :16]
            answers[a] = stamps, stamps[chosen]
            elapsed += time.process_time() - t
        for j, uid in enumerate(uids):
            if uid not in ref:
                continue
            assert ref[uid]["key"] == k
            lo, hi = labels[uid]
            hit = lambda x: int(np.any((lo <= x) & (x < hi)))
            r = dict(key=k, uid=uid)
            for a, (ts, selections) in answers.items():
                r[a] = hit(selections[j])
                r[a + "_stored"] = hit(ts)
            rows.append(r)
    assert (
        len(meta) == 83
        and len(rows) == len(ref) == len({r["uid"] for r in rows}) == 1089
    )
    keys = np.array([r["key"] for r in rows])
    totals = {a: sum(r[a] for r in rows) for a in rows[0] if a not in ("key", "uid")}
    tests = {
        a
        + suffix: inference(
            keys, np.array([r["P" + suffix] - r[a + suffix] for r in rows])
        )
        for a in "DFU"
        for suffix in ("", "_stored")
    }
    passed = all(tests[a]["ci"][0] > 0 and tests[a]["p"] < 0.05 for a in "DF")
    gaps = np.concatenate([v["gaps"] for v in meta.values()])
    stats = dict(
        bytes=SIZE,
        write_cpu=sum(v["cpu"] for v in meta.values()),
        read_cpu=elapsed,
        gaps_ms=np.percentile(gaps, [0, 50, 90, 100]).tolist(),
        writes={a: sum(v["arms"][a]["writes"] for v in meta.values()) for a in ARMS},
    )
    write(
        root / "report.json",
        dict(
            at=reader.now(),
            design=design,
            passed=passed,
            complete=True,
            stats=stats,
            tests=tests,
            totals=totals,
            rows=rows,
        ),
    )
    print(stats, totals, tests["D"], tests["F"])


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    if not (root / "metrics.json").exists():
        (root / "states").mkdir()
        jobs = [
            (root, src, k, v["inputs"]) for k, v in read(src / "routes.json").items()
        ]
        with Pool(5) as pool:
            meta = dict(pool.imap(replay, jobs))
        write(root / "metrics.json", meta)
    report(root, cfg, src, read(root / "metrics.json"))
