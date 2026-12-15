"""Separate compression at search and display using the two untimed off-diagonals."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_equal_scale import (
    LEASE,
    freeze,
    load_small,
    read,
    reader,
    tasks,
    work,
    write,
)
from script.run_mid_ties import original
from script_core.capacity_curve import rotate
from script_core.long_memory import load

DESIGN = "44f782a5afe5c1f65c2e67587412532fa43cdbd1bdcbdb6c35889ba0ea085691"
ENTRY = "script/run_codec_cross.py"
CODES = {"H": ("matched", "rotated"), "L": ("compact", "donor_compact")}


def archive(path):
    tag = path.name[:2]
    assert tag in ("H_", "L_")
    _, times, images = load(path, True) if tag == "H_" else load_small(path)
    return 192, times, images


def selections(k, h, l):
    assert h.keys() == l.keys()
    donors = rotate(k, list(h))
    result = {}
    for tag, group in [("H", h), ("L", l)]:
        own, rot = CODES[tag]
        result[tag] = {}
        for u, q in group.items():
            assert q["prompt"] == l[u]["prompt"]
            v = q["views"]
            assert v[rot] == group[donors[u]]["views"][own]
            for a in (own, rot):
                assert len(v[a]) == 16 and v[a] == sorted(set(v[a]))
            result[tag][u] = {
                "prompt": q["prompt"],
                "views": {"own": v[own], "donor": v[rot]},
            }
    return result


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    eq = ROOT / spec["source"]
    assert reader.sha(eq / "design.json") == spec["source_sha"]
    jobs = {}
    banks = {}
    refs = {}
    meta = {}
    for i, _, old, links, low, paths, first in tasks(eq):
        high = read(old / "queries.json")
        del low["_control64"]
        assert low.keys() == high.keys()
        for m in LEASE:
            d = eq / f"{m}-{i}"
            reader.clean.verify(d)
            q = read(d / "queries.json")
            del q["_control64"]
            assert q == low
        for k, h in high.items():
            a = selections(k, h, low[k])
            hp = (old / "banks" / k).resolve()
            lp = paths[k].resolve()
            for m in LEASE:
                assert (eq / f"{m}-{i}/banks" / k).resolve() == lp
            with hp.open("rb") as f, lp.open("rb") as g:
                assert f.read(4) == g.read(4)

            # Validate identical stored instants, even when not selected by either reader.
            def stamps(path, width):
                data = path.read_bytes()
                assert len(data) == 4 + 192 * width
                return [
                    int.from_bytes(data[j : j + 4], "little") / 1000
                    for j in range(4, len(data), width)
                ]

            times = stamps(hp, 16384)
            assert times == stamps(lp, 5461) == sorted(set(times))
            if not jobs:
                assert first in h
                for tag, path in (("H", hp), ("L", lp)):
                    u = "gate" + tag
                    key = tag + "_gate"
                    seq = a[tag][first]["views"]["own"]
                    jobs[key] = {
                        u: {"prompt": h[first]["prompt"], "views": {"matched": seq}}
                    }
                    banks[key] = path
                    for mode in LEASE:
                        if tag == "H":
                            ref = (
                                read(old / "shards/s0" / (first + ".json"))
                                if mode == "32b"
                                else original(links[k], first)
                            )["matched"]
                        else:
                            ref = read(
                                eq / f"{mode}-{i}/shards/s0" / (first + ".json")
                            )["compact"]
                        assert seq == ref["presentation"]
                        refs.setdefault(mode, {})[tag] = {
                            "times": seq,
                            "uid": u,
                            "raw": ref["raw"],
                        }
            for display, path, search in (("H", hp, "L"), ("L", lp, "H")):
                key = display + "_" + k
                assert key not in jobs
                jobs[key] = {
                    search + display + "_" + u: q for u, q in a[search].items()
                }
                banks[key] = path
                assert all(
                    set(seq) <= set(times)
                    for q in jobs[key].values()
                    for seq in q["views"].values()
                )
            for uid in h:
                assert uid not in meta
                meta[uid] = (i, k, old, links[k])
    assert len(meta) == 1274 and sum(map(len, jobs.values())) == 2550
    return eq, jobs, banks, meta, refs


def prepare(root):
    _, jobs, banks, _, refs = inputs(root)
    for size, lease in LEASE.items():
        d = root / size
        (d / "banks").mkdir(parents=True)
        for key, path in banks.items():
            (d / "banks" / key).symlink_to(path)
        write(d / "reference.json", refs[size]["H"])
        write(d / "anchors.json", refs[size])
        write(d / "queries.json", jobs)
        write(
            d / "protocol.json",
            {
                "size": size,
                "questions": sum(map(len, jobs.values())),
                "lease": lease,
                "at": reader.now(),
                "model": str(reader.MODEL if size == "32b" else reader.MODEL_7B),
            },
        )
        freeze(d, design=DESIGN)
        print(d, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root)
    else:
        assert reader.sha(root / "design.json") == DESIGN
        cfg = read(root / "protocol.json")
        size = cfg["size"]
        if a.cmd == "supervise":
            assert a.gpu
            reader.GPU_COUNT = 1
            reader.ROOT = root / "runtime"
            reader.ENTRY = ENTRY
            reader.LEASE_MIB = LEASE[size]
            reader.supervise(root, list(a.gpu))
        else:
            if size == "7b":
                reader.MODEL = reader.MODEL_7B
            assert str(reader.MODEL) == cfg["model"]
            work(
                root,
                per_gpu="18GiB" if size == "7b" else "69GiB",
                reference=read(root / "reference.json"),
                archive_loader=archive,
            )
