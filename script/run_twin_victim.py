"""Compare eviction decisions with identical admitted images at every prefix."""

from pathlib import Path
import argparse, sys, time, hashlib
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_edge import (
    source,
    metadata,
    read,
    reader,
    write,
    freeze,
    pilot,
    Ledger,
    frames,
    LEASE,
)
from script_core.twin_victim import Matched, ARMS, SIZE

DESIGN = "6b72196c0346d167a515bf2784c928bf3d8ec4189540492294f12f25983088fa"
ENTRY = "script/run_twin_victim.py"


def sources(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    edge = ROOT / cfg["source"]
    for key, name in [
        ("sha", "design"),
        ("records", "records"),
        ("reference", "report"),
    ]:
        assert reader.sha(edge / (name + ".json")) == cfg[key]
    return edge, source(edge)


def replay(job):
    dest, src, k, end, prior, digest, sha = job
    cv2.setNumThreads(1)
    path = src / "gpu/videos" / k
    codes = src / "gpu/shards/s0" / (k + ".bin")
    assert reader.sha(path) == sha and reader.sha(codes) == digest
    ledger = Ledger(codes.read_bytes())
    assert ledger.n == prior["n"]
    stores = {a: Matched(a) for a in ARMS}
    t0 = time.process_time()
    for i, (t, rgb) in enumerate(frames(path, end)):
        key = ledger.at(i)
        assert key[1] == t < end
        x = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420).tobytes()
        assert hashlib.sha256(x).hexdigest() == prior["fingerprints"][i]
        for s in stores.values():
            s.push(t, x, key[-1])
        assert len({s.header for s in stores.values()}) == 1
    assert i + 1 == ledger.n
    outputs = {}
    for a, s in stores.items():
        s.close()
        if a == "P":
            assert hashlib.sha256(s.data).hexdigest() == prior["arms"]["P"]["sha"]
        f = dest / (k + "_" + a + ".bin")
        f.write_bytes(s.encode())
        outputs[a] = reader.sha(f)
    assert len({s.header for s in stores.values()}) == 1
    _, _, n, g, w, c, _ = stores["P"].header
    return k, dict(
        n=n,
        commits=g,
        accepted=w,
        copies=c,
        cpu=time.process_time() - t0,
        hashes=outputs,
    )


def materialize(root, edge, k, rec, old, prior):
    images = {}
    ids = {}
    for a in ARMS:
        f = root / "states" / (k + "_" + a + ".bin")
        assert reader.sha(f) == rec["hashes"][a]
        rows = Matched.restore(f.read_bytes()).read()
        ids[a] = []
        for (i, t, _, _), buf in rows:
            ids[a].append(i)
            assert hashlib.sha256(buf).hexdigest() == prior["fingerprints"][i]
            images[i] = (
                t,
                cv2.cvtColor(
                    np.frombuffer(buf, np.uint8).reshape(294, 336),
                    cv2.COLOR_YUV2RGB_I420,
                ),
            )
        assert len(set(ids[a])) == 8
    indices = sorted(images)
    x = np.stack([images[i][1] for i in indices])
    arms = {a: [indices.index(i) for i in seq] for a, seq in ids.items()}
    y = np.load(edge / "7b/frames" / (k + ".npy"))[old["arms"]["P"]]
    assert np.array_equal(x[arms["P"]], y)
    anchor = read(edge / "7b/shards/s0" / (k + ".json"))["P"]
    archived = {a: anchor for a in ARMS if np.array_equal(x[arms[a]], y)}
    return (
        dict(
            ordinals=indices,
            times=[images[i][0] for i in indices],
            arms=arms,
            n=rec["n"],
            untimed=list(ARMS),
            archived=archived,
        ),
        x,
    )


def prepare(root):
    edge, src = sources(root)
    d = root / "7b"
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
    assert len(records) == 284 and sum(v["n"] for v in records.values()) == 62556
    write(root / "records.json", records)
    reader.clean.verify(edge / "7b")
    old = read(edge / "7b/cases.json")
    (d / "frames").mkdir(parents=True)
    cv2.setNumThreads(1)
    cases = {}
    for uid, q in metadata(src).items():
        for b in "AB":
            k = uid + "_" + b
            assert all(old[k][a] == q[a] for a in ["question", "options"])
            c, x = materialize(root, edge, k, records[k], old[k], prior[k])
            assert max(c["times"]) < q["t_query"]
            cases[k] = dict(c, question=q["question"], options=q["options"])
            np.save(d / "frames" / (k + ".npy"), x, allow_pickle=False)
    write(d / "cases.json", cases)
    write(
        d / "protocol.json",
        dict(
            at=reader.now(),
            model=str(reader.MODEL_7B),
            lease=LEASE,
            branches=len(cases),
            bytes=SIZE,
            records=reader.sha(root / "records.json"),
        ),
    )
    freeze(d, design=DESIGN)
    print("ready", len(cases), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    d = a.out.resolve()
    assert reader.sha(d / "design.json") == DESIGN
    if a.cmd == "prepare":
        prepare(d)
    elif a.cmd == "supervise":
        assert a.gpu
        reader.ROOT = d / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = LEASE
        reader.supervise(d, list(a.gpu))
    else:
        reader.clean.verify(d)
        pilot.work(d, ARMS, large=False)
