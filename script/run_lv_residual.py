"""Matched residual retrieval and diversity on the sealed Mini bank."""

import sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_lv_diverse import (
    reader,
    read,
    write,
    Mini,
    inputs,
    COUNT,
    ROOM,
    HEADER,
    choose,
)
from script_core.lv_residual import groups, residual, project

DESIGN = "0e7c77a6a11785a7a7879d5aef21f2d487a9163221bb8943d5705a6b6ea99ec2"
ARMS = "DVHXAPGI"


def source(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    prior = ROOT / cfg["source"]
    assert reader.sha(prior / "report.json") == cfg["sha"]
    mini = ROOT / read(prior / "design.json")["mini"]
    _, dense, _ = inputs(mini)
    spec = read(dense / "design.json")
    src = ROOT / spec["source"]
    assert reader.sha(src / "routes.json") == spec["routes_sha"]
    return prior, mini, spec, src


def batches(root):
    _, mini, _, src = source(root)
    routes = read(src / "routes.json")
    for k, v in read(mini / "metrics.json").items():
        path = mini / "states" / k
        vec = src / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(path) == v["sha"] and reader.sha(vec) == routes[k]["inputs"]
        obj = Mini.restore(path.read_bytes())
        assert obj.info[0]
        with np.load(vec) as z:
            yield k, obj, z["uids"].tolist(), z["text"]


def select(obj, q):
    order = sorted(range(COUNT), key=obj.ordinal)
    sites = [obj.ordinal(j) for j in order]
    slots = [obj.slot(j)[4:] for j in order]
    times = np.array([HEADER.unpack_from(b)[0] for b in slots]) / 1000
    x = np.stack([np.frombuffer(b, np.int8, offset=ROOM) for b in slots]).astype(
        np.float32
    )
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    s = q @ x.T
    sim = x @ x.T
    rank = np.argsort(-s, kind="stable")
    classes = groups(obj, sites)
    adjusted = {a: residual(s, g) for a, g in classes.items()}
    adjusted.update(G=project(q, x, obj.matrix()), I=project(q, x, x))
    ranks = {}
    for a, y in adjusted.items():
        np.put_along_axis(y, rank[:, :8], -np.inf, axis=1)
        ranks[a] = np.argsort(-y, kind="stable")[:, :-8]
    choices = []
    for i, r in enumerate(rank.tolist()):
        d = dict(D=r[:16], V=choose(r, similar=sim))
        for a, y in ranks.items():
            d[a] = choose(r[:8] + y[i].tolist(), similar=sim)
        assert all(t[:8] == r[:8] and len(t) == len(set(t)) == 16 for t in d.values())
        choices.append({a: times[t].tolist() for a, t in d.items()})
    return choices, dict(
        groups=len(set(classes["H"])),
        changed=sum(x != y for x, y in zip(classes["H"], classes["A"])),
    )


def main(root):
    jobs = {}
    counts = {}
    cpu = 0
    for k, obj, ids, text in batches(root):
        start = time.process_time()
        choices, counts[k] = select(obj, text)
        cpu += time.process_time() - start
        for uid, c in zip(ids, choices, strict=True):
            assert uid not in jobs
            jobs[uid] = dict(key=k, times=c)
    write(root / "choices.json", dict(design=DESIGN, cpu=cpu, counts=counts, jobs=jobs))
    print(cpu, len(jobs), len(counts))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
