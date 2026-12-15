"""Oracle time-span insertion vs matched outside-span replacement in Key8."""

import argparse
import math
import sys
from bisect import bisect_left
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_index_route import LEASE, archive, freeze, read, reader, work, write

DESIGN = "e6e8dadbe2b9890a6e73d33ebdd2a09f60c67827692b9f0a737e0d4846a58e3b"
ENTRY = "script/run_missed_evidence.py"


def intervention(times, scores, base, interval):
    values = dict(zip(times, scores, strict=True))
    if (
        times != sorted(set(times))
        or len(base) != 16
        or not all(map(math.isfinite, scores))
    ):
        raise ValueError("invalid scores or timestamps")
    order = sorted(times, key=lambda t: (-values[t], t))
    if sorted(order[:16]) != base:
        raise ValueError("inconsistent original selection")
    lo, hi = interval
    if not lo < hi:
        raise ValueError("invalid span")
    hits = [t for t in order if lo <= t < hi]
    if not hits or any(lo <= t < hi for t in base):
        return None
    keep = sorted(order[:15])
    target = hits[0]
    pos = bisect_left(keep, target)

    def distance(t):
        return (
            abs(bisect_left(keep, t) - pos),
            abs(values[t] - values[target]),
            abs(t - target),
            t,
        )

    outside = [t for t in order[16:] if not lo <= t < hi]
    if not outside:
        raise ValueError("no valid placebo")
    placebo = min(outside, key=distance)
    gap, score_gap, *_ = distance(placebo)
    return {
        "base": base,
        "target": sorted(keep + [target]),
        "placebo": sorted(keep + [placebo]),
    }, {
        "removed": order[15],
        "target": target,
        "placebo": placebo,
        "slot": pos,
        "gap": gap,
        "score_gap": score_gap,
        "stored": len(hits),
        "duration": hi - lo,
    }


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    d = src / "7b"
    assert (
        reader.sha(src / "design.json") == cfg["design"]
        and reader.sha(d / "frozen_hashes.json") == cfg["frozen"]
    )
    reader.clean.verify(d)
    parent = read(src / "design.json")
    storage = ROOT / parent["index"] / "gpu/shards/s0"
    assert reader.sha(storage / "builds.json") == parent["index_sha"]
    builds = read(storage / "builds.json")
    ann = ROOT / cfg["labels"]
    assert reader.sha(ann) == cfg["labels_sha"]
    spans = {r["uid"]: r["interval"] for r in read(ann)["rows"]}
    routes = read(d / "routes.json")
    q = read(d / "queries.json")
    jobs = {n: q[n] for n in ("mid_control", "compact_control")}
    banks = {n: (d / "banks" / n).resolve(strict=True) for n in jobs}
    selection = {}
    archives = {}
    for u, row in routes.items():
        if row["clock"] or not spans[u]:
            continue
        k = row["key"]
        path = d / "banks" / ("index_N_" + k)
        if k not in archives:
            assert reader.sha(path) == builds[k]["sha"]
            scores = read(storage / (k + ".json"))
            assert scores["times"] == archive(path)[1]
            archives[k] = scores
        scores = archives[k]
        base = row["routed"]["K"]
        assert base == row["semantic"]["K"]
        res = intervention(
            scores["times"], scores["key8"][scores["uids"].index(u)], base, spans[u]
        )
        if res is None:
            continue
        views, meta = res
        name = "index_missed_" + k
        jobs.setdefault(name, {})[u] = {"prompt": row["prompt"], "views": views}
        banks[name] = path.resolve(strict=True)
        selection[u] = dict(key=k, **meta)
    assert len(selection) == 296 and sum(map(len, jobs.values())) == 298
    return jobs, banks, selection, read(d / "anchors.json")


def prepare(root):
    jobs, banks, selection, anchors = inputs(root)
    d = root / "7b"
    (d / "banks").mkdir(parents=True)
    for k, path in banks.items():
        (d / "banks" / k).symlink_to(path)
    for tag, z in (("anchors", anchors), ("queries", jobs), ("selection", selection)):
        write(d / (tag + ".json"), z)
    write(
        d / "protocol.json",
        {
            "at": reader.now(),
            "size": "7b",
            "lease": LEASE["7b"],
            "questions": 298,
            "model": str(reader.MODEL_7B),
        },
    )
    freeze(d, design=DESIGN)
    print(
        len(selection), len(banks) - 2, sum(r["gap"] == 0 for r in selection.values())
    )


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
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = LEASE["7b"]
        reader.ENTRY = ENTRY
        reader.ROOT = d / "runtime"
        reader.supervise(d, list(a.gpu))
    else:
        reader.MODEL = reader.MODEL_7B
        assert str(reader.MODEL) == read(d / "protocol.json")["model"]
        work(
            d,
            per_gpu="18GiB",
            archive_loader=archive,
            reference=read(d / "anchors.json")["mid"],
        )
