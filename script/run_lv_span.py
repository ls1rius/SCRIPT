"""One forward pass per video. Hash sidecars are audit-only."""

import sys, time, hashlib
from pathlib import Path
from multiprocessing import Pool

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand import read, write, reader, sources, tape, np
from script_core.lv_dispute import Dispute, SIZE, cv2, thumbnail, ordinal, AUX, MAX
from script_core.lv_span import Span


def replay(job):
    root, src, dense, base, k, sha = job
    info = read(src / "verified" / (k + ".json"))
    stream = dense / "gpu/tapes" / k
    path = dense / "gpu/shards/s0" / (k + ".npz")
    assert (
        reader.sha(path) == info["input"]
        and reader.sha(stream) == read(dense / "gpu/protocol.json")["streams"][k]["sha"]
    )
    with np.load(path) as z:
        keys = z["keys"]
    objs = {a: Span(k, (src / "codebook.bin").read_bytes(), a) for a in "SW"}
    mat = objs["S"].matrix()
    hashes = []
    cpu = dict(S=0.0, W=0.0, tiny=0.0)
    minimum = SIZE
    small = {}
    dropped = resumes = commits = 0
    with stream.open("rb") as f:
        for i, p in enumerate(tape(f)):
            t = time.process_time()
            tiny = thumbnail(p, i)
            cpu["tiny"] += time.process_time() - t
            hashes.append(hashlib.sha256(tiny).digest())
            counts = []
            for a, d in objs.items():
                t = time.process_time()
                counts.append(d.push(p, keys[i], mat, tiny=tiny))
                cpu[a] += time.process_time() - t
            assert counts[0] == counts[1]
            free, lost, commit = counts[0]
            minimum = min(minimum, free)
            if free < MAX:
                small[i] = free
            dropped += lost
            commits += commit
            if i % 500 == 499:
                objs = {a: Span.restore(d.encode()) for a, d in objs.items()}
                resumes += 1
    assert i + 1 == len(keys)
    old = base / "states" / k
    assert reader.sha(old) == sha
    out = {}
    for a, d in objs.items():
        d.close()
        path = root / "states" / (k + "_" + a)
        path.write_bytes(d.encode())
        x = Span.restore(path.read_bytes())
        assert x.stripped() == old.read_bytes()
        assert AUX.unpack(x.extra) == (commits - dropped, commits)
        for pair in x.pairs():
            for t in pair:
                assert hashes[ordinal(t)] == hashlib.sha256(t).digest()
                assert cv2.imdecode(np.frombuffer(t, np.uint8, offset=6), 1).shape == (
                    36,
                    64,
                    3,
                )
        out[a] = reader.sha(path)
    return k, dict(
        n=len(keys),
        cpu=cpu,
        resumes=resumes,
        minimum=minimum,
        small=small,
        dropped=dropped,
        commits=commits,
        sha=out,
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    root = Path(sys.argv[1])
    assert (
        reader.sha(root / "design.json")
        == "f9a5f539dc5e4fea744e81c0198087feb542cd2727a14330f1dd953bb7852bbf"
    )
    spec = read(root / "design.json")
    base = ROOT / spec["source"]
    assert reader.sha(base / "sealed.json") == spec["seal"]
    _, src, dense = sources(base)
    jobs = [
        (root, src, dense, base, k, v["sha"])
        for k, v in read(base / "sealed.json")["results"].items()
    ]
    (root / "states").mkdir()
    results = {}
    with Pool(6) as pool:
        for k, v in pool.imap_unordered(replay, jobs):
            results[k] = v
            write(root / "progress.json", dict(done=len(results), at=reader.now()))
    assert len(results) == 83
    write(root / "sealed.json", dict(size=SIZE, results=results))
