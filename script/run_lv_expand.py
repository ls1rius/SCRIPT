"""Replay 169 full-size slots and compare all original 152 live packets after sealing."""

from pathlib import Path
from multiprocessing import Pool
import sys, time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_journal import read, write, reader, paths, tape, Journal
from script_core.lv_expand import Expanded, SIZE, COUNT, spread

DESIGN = "986a4c8a38502ef02c68238c343a71f5f03230e78b8909c04b7d83b0bef111ce"


def sources(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    first = ROOT / cfg["source"]
    assert reader.sha(first / "check.sha") == cfg["check"]
    src = ROOT / read(first / "design.json")["source"]
    return first, src, paths(src)


def replay(job):
    root, src, dense, k = job
    info = read(src / "verified" / (k + ".json"))
    stream = dense / "gpu/tapes" / k
    path = dense / "gpu/shards/s0" / (k + ".npz")
    assert (
        reader.sha(path) == info["input"]
        and reader.sha(stream) == read(dense / "gpu/protocol.json")["streams"][k]["sha"]
    )
    with np.load(path) as z:
        keys = z["keys"]
    obj = Expanded(k, (src / "codebook.bin").read_bytes())
    mat = obj.matrix()
    start = time.process_time()
    cpu = 0
    resumes = 0
    with stream.open("rb") as f:
        for i, p in enumerate(tape(f)):
            t = time.process_time()
            obj.push(p, keys[i], mat)
            cpu += time.process_time() - t
            if i % 500 == 499:
                obj = Expanded.restore(obj.encode())
                resumes += 1
    obj.close()
    elapsed = time.process_time() - start
    assert obj.header[2] == i + 1 == len(keys)
    out = root / "states" / k
    out.write_bytes(obj.encode())
    copy = Expanded.restore(out.read_bytes())
    assert reader.sha(src / "states" / k) == info["sha"]
    ref = Journal.restore((src / "states" / k).read_bytes())
    assert np.array_equal(ref.records(), copy.records())
    for j in range(152):
        assert bytes(ref.images.payload(j)) == copy.evidence(ref.images.info(j)[0])
    assert all(copy.evidence(j) for j in spread(i + 1, COUNT))
    return k, dict(
        n=i + 1,
        resumes=resumes,
        cpu=elapsed,
        push=cpu,
        writes=copy.images.header[-1],
        sha=reader.sha(out),
    )


def run(root):
    _, src, dense = sources(root)
    (root / "states").mkdir()
    jobs = [(root, src, dense, k) for k in read(src / "metrics.json")]
    results = {}
    with Pool(4) as pool:
        for k, v in pool.imap_unordered(replay, jobs):
            results[k] = v
            write(root / "progress.json", dict(done=len(results), at=reader.now()))
    assert len(results) == 83
    totals = {
        m: sum(v[m] for v in results.values())
        for m in ("n", "resumes", "cpu", "push", "writes")
    }
    print(SIZE, totals)
    write(root / "sealed.json", dict(size=SIZE, totals=totals, results=results))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
