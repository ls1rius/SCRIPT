"""Fresh once-through image stream, per-arrival cached CLIP sign encoder."""

from pathlib import Path
import sys, argparse, hashlib, time
import numpy as np
import cv2
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_capacity_order import freeze, pilot, read, reader, write
from script.run_twin_ledger import metadata, Ledger, frames
from script_core.twin_edge import Edge, ARMS, SIZE

DESIGN = "11d5fa5e7934ef5133aed7922afdb6026aee87aa7bdfbfebb09ae94bd6cdf63d"
ENTRY = "script/run_twin_edge.py"
LEASE = 21504


def source(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    assert reader.sha(src / "gpu/shards/s0/hashes.json") == cfg["hashes"]
    assert reader.sha(src / "gpu/frozen_hashes.json") == cfg["frozen"]
    return src


def replay(job):
    dest, src, k, c, digest, video_sha = job
    cv2.setNumThreads(1)
    path = src / "gpu/videos" / k
    codes = src / "gpu/shards/s0" / (k + ".bin")
    assert reader.sha(path) == video_sha and reader.sha(codes) == digest
    archive = Ledger(codes.read_bytes())
    writers = {a: Edge(a) for a in ARMS}
    fingerprints = []
    elapsed = {a: 0.0 for a in ARMS}
    count = 0
    start = time.process_time()
    for i, (t, rgb) in enumerate(frames(path, c["end"])):
        _, ts, _, _, key = archive.at(i)
        assert t == ts and t < c["end"]
        if str(i) in c["rgb"]:
            assert [t, hashlib.sha256(rgb).hexdigest()] == c["rgb"][str(i)]
            count += 1
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420).tobytes()
        fingerprints.append(hashlib.sha256(image).hexdigest())
        for a, e in writers.items():
            t0 = time.process_time()
            e.push(t, image, key)
            elapsed[a] += time.process_time() - t0
    assert count == len(c["rgb"]) and len(fingerprints) == archive.n == c["n"]
    outputs = {}
    for a, e in writers.items():
        e.close()
        f = dest / (k + "_" + a + ".bin")
        f.write_bytes(e.data)
        check = Edge.restore(f.read_bytes())
        assert len(check.read()) == 8 and check.header[2] == archive.n
        for (i, t, _, _), buf in check.read():
            assert (
                fingerprints[i] == hashlib.sha256(buf).hexdigest()
                and t == archive.at(i)[1]
            )
        outputs[a] = dict(
            sha=reader.sha(f),
            commits=e.header[3],
            accepted=e.header[4],
            copies=e.header[5],
            cpu=elapsed[a],
        )
    assert len({(v["commits"], v["accepted"]) for v in outputs.values()}) == 1
    return k, dict(
        arms=outputs,
        n=archive.n,
        total_cpu=time.process_time() - start,
        fingerprints=fingerprints,
    )


def images(root, k, rec):
    images = {}
    picks = {}
    for a in ARMS:
        f = root / "states" / (k + "_" + a + ".bin")
        assert reader.sha(f) == rec["arms"][a]["sha"]
        rows = Edge.restore(f.read_bytes()).read()
        picks[a] = [v[0] for v, p in rows]
        for (i, t, _, _), buf in rows:
            assert hashlib.sha256(buf).hexdigest() == rec["fingerprints"][i]
            images[i] = (
                t,
                cv2.cvtColor(
                    np.frombuffer(buf, np.uint8).reshape(-1, 336),
                    cv2.COLOR_YUV2RGB_I420,
                ),
            )
    ids = sorted(images)
    arms = {a: [ids.index(i) for i in idx] for a, idx in picks.items()}
    return dict(
        ordinals=ids,
        times=[images[i][0] for i in ids],
        arms=arms,
        n=rec["n"],
        untimed=list(ARMS),
    ), np.stack([images[i][1] for i in ids])


def prepare(root):
    src = source(root)
    d = root / "7b"
    dest = root / "states"
    dest.mkdir()
    frozen = read(src / "gpu/frozen_hashes.json")
    cfg = src / "gpu/protocol.json"
    assert reader.sha(cfg) == frozen["protocol.json"]
    checks = read(cfg)["checks"]
    hashes = read(src / "gpu/shards/s0/hashes.json")
    jobs = [
        (dest, src, k, c, hashes[k], frozen["videos/" + k]) for k, c in checks.items()
    ]
    records = {}
    with ProcessPoolExecutor(6) as pool:
        for k, rec in pool.map(replay, jobs):
            records[k] = rec
            write(
                root / "progress.json",
                dict(at=reader.now(), completed=len(records), planned=len(jobs)),
            )
    assert len(records) == 284 and sum(v["n"] for v in records.values()) == 62556
    write(root / "records.json", records)
    (d / "frames").mkdir(parents=True)
    cv2.setNumThreads(1)
    cases = {}
    for uid, q in metadata(src).items():
        for b in "AB":
            k = uid + "_" + b
            case, x = images(root, k, records[k])
            assert max(case["times"]) < q["t_query"]
            np.save(d / "frames" / (k + ".npy"), x, allow_pickle=False)
            cases[k] = dict(case, question=q["question"], options=q["options"])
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
