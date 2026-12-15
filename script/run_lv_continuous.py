"""Consume verified per-video caches as they seal. No reader before the last write."""

from pathlib import Path
import sys, time
import numpy as np
from multiprocessing import Pool

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.cache_lv_continuous import reader, read, write, DESIGN
from script.run_lv_edge import replay, report, inference
from script.audit_lv_edge import run as audit


def validate(root, k, digest):
    f = root / "gpu/shards/s0" / (k + ".npz")
    assert reader.sha(f) == digest
    with np.load(f) as z:
        ts, keys = z["ts"], z["keys"]
    assert (
        keys.shape == (len(ts), 768)
        and keys.dtype == np.int8
        and np.all(np.diff(ts) > 0)
    )
    with np.load(root / "gpu/base" / f.name) as z:
        assert np.array_equal(keys[z["idx"]], z["keys"])
        assert np.array_equal(ts[z["idx"]], z["ts"])
    return len(ts)


def consume(job):
    root, k, digest = job
    n = validate(root, k, digest)
    key, v = replay((root, root, k, digest), continuous=True)
    assert v["n"] == n
    v["input"] = digest
    write(root / "verified" / (key + ".json"), v)
    return key


def compare(root, cfg):
    prior = ROOT / cfg["sparse"] / "report.json"
    assert reader.sha(prior) == cfg["sparse_sha"]
    ref = {r["uid"]: r for r in read(prior)["rows"]}
    rows = read(root / "report.json")["rows"]
    assert all(r["key"] == ref[r["uid"]]["key"] for r in rows)
    keys = [r["key"] for r in rows]
    tests = {}
    for a in ("P", "D", "F", "U", "P-D", "P-F"):
        for suffix in ("", "_stored"):

            def score(r):
                terms = a.split("-")
                return r[terms[0] + suffix] - (
                    r[terms[1] + suffix] if len(terms) > 1 else 0
                )

            diff = np.array([score(r) - score(ref[r["uid"]]) for r in rows])
            tests[a + suffix] = inference(keys, diff)
    write(
        root / "density.json",
        dict(
            at=reader.now(),
            tests=tests,
            reference=cfg["sparse_sha"],
            report=reader.sha(root / "report.json"),
        ),
    )


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    assert reader.sha(src / "routes.json") == cfg["routes_sha"]
    routes = read(src / "routes.json")
    d = root / "gpu"
    out = d / "shards/s0"
    controller = read(d / "control/launch.json")["pid"]
    (root / "states").mkdir(exist_ok=True)
    (root / "verified").mkdir(exist_ok=True)
    with Pool(3) as pool:
        while True:
            status = read(d / "control/queue_status.json")
            if status["state"] not in ("complete", "running", "waiting_for_gpu"):
                raise RuntimeError(status["state"])
            hashes = read(out / "hashes.json") if (out / "hashes.json").exists() else {}
            jobs = [
                (root, k, v)
                for k, v in hashes.items()
                if not (root / "verified" / (k + ".json")).exists()
            ]
            if jobs:
                for key in pool.imap(consume, jobs):
                    print(key, "sealed", flush=True)
                continue
            if status["state"] == "complete":
                break
            if not Path("/proc", str(controller)).exists():
                if read(d / "control/queue_status.json")["state"] == "complete":
                    continue
                raise RuntimeError("controller ended without completion")
            time.sleep(12)
    reader.clean.verify(d)
    assert len(hashes) == 83 and set(hashes) == set(routes)
    meta = {k: read(root / "verified" / (k + ".json")) for k in hashes}
    for k, v in meta.items():
        assert v["input"] == hashes[k]
        assert reader.sha(src / "gpu/shards/s0" / (k + ".npz")) == routes[k]["inputs"]
    assert sum(v["n"] for v in meta.values()) == 340416
    write(root / "metrics.json", meta)
    report(root, cfg, src, meta, design=DESIGN)
    audit(root, design=DESIGN, feature_root=root)
    compare(root, cfg)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
