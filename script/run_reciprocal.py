"""Swap only target or remaining pictures between paired questions on a fixed bank."""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_index_route import LEASE, archive, freeze, read, reader, work, write
from script_core.reciprocal_read import match, split

DESIGN = "220b116f5a0156eb2dd95e048e66c195a14656a8772b58dd73292b13d0c69a47"
ENTRY = "script/run_reciprocal.py"
LARGE = "cf19b90f328b75d1ca4198694e2da27f021969188c8996b06ab17aedb7a2b9d7"


def inputs(root, mode):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    d = src / mode
    assert reader.sha(src / "design.json") == cfg["design"]
    assert reader.sha(d / "frozen_hashes.json") == (
        LARGE if mode == "32b" else cfg["frozen"]
    )
    reader.clean.verify(d)
    w = read(src / "design.json")
    storage = ROOT / w["index"] / "gpu/shards/s0"
    assert reader.sha(storage / "builds.json") == w["index_sha"]
    builds = read(storage / "builds.json")
    ann = ROOT / cfg["labels"]
    assert reader.sha(ann) == cfg["labels_sha"]
    spans = {r["uid"]: r["interval"] for r in read(ann)["rows"]}
    routes = read(d / "routes.json")
    q = read(d / "queries.json")
    jobs = {n: q[n] for n in ("mid_control", "compact_control")}
    banks = {n: (d / "banks" / n).resolve(strict=True) for n in jobs}
    groups = defaultdict(dict)
    for u, z in routes.items():
        if not z["clock"] and spans[u]:
            groups[z["key"]][u] = z["routed"]["K"]
    assert sum(map(len, groups.values())) == 1089
    pairs = []
    for k, group in sorted(groups.items()):
        choices = match(k, group, spans)
        if not choices:
            continue
        path = d / "banks" / ("index_N_" + k)
        assert reader.sha(path) == builds[k]["sha"]
        times = set(archive(path)[1])
        name = "index_pair_" + k
        banks[name] = path.resolve(strict=True)
        jobs[name] = {}
        for u, v, m, left, right in choices:
            moved = {}
            for i, j, x in [(u, v, left), (v, u, right)]:
                prompt = routes[i]["prompt"]
                assert q["index_N_" + k]["KN_" + i] == {
                    "prompt": prompt,
                    "views": {"read": x["OO"]},
                }
                assert all(set(view) <= times for view in x.values())

                def positions(values, span):
                    return [values.index(t) for t in split(values, span)[0]]

                moved[i] = [
                    positions(x["O" + h], spans[i]) != positions(x["P" + h], spans[j])
                    for h in ("O", "P")
                ]
                jobs[name][i] = {
                    "prompt": prompt,
                    "views": {arm: x[arm] for arm in ("PO", "OP", "PP")},
                }
            pairs.append({"key": k, "uids": [u, v], "m": m, "moved": moved})
    assert len(pairs) > 0 and sum(map(len, jobs.values())) == 2 * len(pairs) + 2
    assert len({u for g in jobs.values() for u in g}) == 2 * len(pairs) + 2
    return jobs, banks, pairs, read(d / "anchors.json")


def prepare(root, mode):
    jobs, banks, pairs, anchors = inputs(root, mode)
    d = root / mode
    if mode == "32b":
        assert read(root / "7b_report.json")["passed"]
        assert pairs == read(root / "7b/pairs.json") and jobs == read(
            root / "7b/queries.json"
        )
    (d / "banks").mkdir(parents=True)
    for k, path in banks.items():
        (d / "banks" / k).symlink_to(path)
    for tag, z in (("anchors", anchors), ("queries", jobs), ("pairs", pairs)):
        write(d / (tag + ".json"), z)
    write(
        d / "protocol.json",
        {
            "at": reader.now(),
            "size": mode,
            "lease": LEASE[mode],
            "questions": 2 * len(pairs) + 2,
            "model": str(reader.MODEL_7B if mode == "7b" else reader.MODEL),
        },
    )
    freeze(d, design=DESIGN)
    print(mode, len(pairs), len(banks) - 2, Counter(z["m"] for z in pairs), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=list(LEASE))
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    d = a.out.resolve()
    assert reader.sha(d / "design.json") == DESIGN
    if a.cmd == "prepare":
        prepare(d, a.mode)
    else:
        spec = read(d / "protocol.json")
        m = spec["size"]
        if a.cmd == "supervise":
            assert a.gpu
            reader.GPU_COUNT = 1
            reader.LEASE_MIB = LEASE[m]
            reader.ENTRY = ENTRY
            reader.ROOT = d / "runtime"
            reader.supervise(d, list(a.gpu))
        else:
            if m == "7b":
                reader.MODEL = reader.MODEL_7B
            assert str(reader.MODEL) == spec["model"]
            work(
                d,
                per_gpu="18GiB" if m == "7b" else "69GiB",
                archive_loader=archive,
                reference=read(d / "anchors.json")["mid"],
            )
