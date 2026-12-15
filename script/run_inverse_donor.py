"""Check stability of equal-byte matching effects with inverse cyclic assignment."""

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
    unpack,
    work,
    write,
)
from script_core.capacity_curve import rotate

DESIGN = "9ab45cf62fe8070dc53caca07168cdee8e62689e3cb621809ae9bd48b949a631"
ENTRY = "script/run_inverse_donor.py"


def reverse_jobs(k, group, arm):
    forward = rotate(k, list(group))
    back = {v: u for u, v in forward.items()}
    assert len(back) == len(group)
    out = {}
    for u, q in group.items():
        assert u != back[u] and (len(group) == 2 or forward[u] != back[u])
        seq = group[back[u]]["views"][arm]
        assert len(seq) == 16 and seq == sorted(set(seq))
        out[arm + "_" + u] = {"prompt": q["prompt"], "views": {"inverse": seq}}
    return out


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    eq = ROOT / spec["source"]
    assert reader.sha(eq / "32b_report.json") == spec["sha"]
    bank = ROOT / read(eq / "design.json")["standalone"] / "packets"
    jobs, banks, anchors = {}, {}, {}
    for i, mid, _, _, low, paths, first in tasks(eq):
        base = mid / f"32b-{i}"
        compressed = eq / f"32b-{i}"
        for p in (base, compressed):
            reader.clean.verify(p)
        assert low == read(compressed / "queries.json")
        del low["_control64"]
        high = read(base / "queries.json")
        assert high.keys() == low.keys()
        for k, h in high.items():
            assert h.keys() == low[k].keys() and all(
                h[u]["prompt"] == low[k][u]["prompt"] for u in h
            )
            for arm, g, d, path, size in [
                ("mid", h, base, bank / k, 1048580),
                ("compact", low[k], compressed, paths[k], 1048516),
            ]:
                assert path.stat().st_size == size
                if arm not in anchors:
                    ref = read(d / "shards/s0" / (first + ".json"))[arm]
                    seq = g[first]["views"][arm]
                    assert ref["presentation"] == seq
                    key = arm + "_control"
                    u = arm + "_anchor"
                    jobs[key] = {
                        u: {"prompt": g[first]["prompt"], "views": {"matched": seq}}
                    }
                    banks[key] = path.resolve()
                    anchors[arm] = {"uid": u, "times": seq, "raw": ref["raw"]}
                key = arm + "_video_" + k
                assert key not in jobs
                jobs[key] = reverse_jobs(k, g, arm)
                banks[key] = path.resolve()
    jobs = {
        k: jobs[k]
        for k in [
            "mid_control",
            "compact_control",
            *[s for s in jobs if "_video_" in s],
        ]
    }
    assert (
        len({u for v in jobs.values() for u in v})
        == sum(map(len, jobs.values()))
        == 2550
    )
    return eq, jobs, banks, anchors


def prepare(root):
    _, jobs, banks, anchors = inputs(root)
    d = root / "32b"
    (d / "banks").mkdir(parents=True)
    for k, p in banks.items():
        (d / "banks" / k).symlink_to(p)
    write(d / "anchors.json", anchors)
    write(d / "queries.json", jobs)
    write(
        d / "protocol.json",
        {
            "size": "32b",
            "questions": 2550,
            "lease": LEASE["32b"],
            "model": str(reader.MODEL),
            "at": reader.now(),
        },
    )
    freeze(d, design=DESIGN)
    print("prepared", len(jobs), sum(map(len, jobs.values())))


def archive(path):
    if path.name.startswith("mid_"):
        return (64, *unpack(path))
    assert path.name.startswith("compact_")
    _, times, images = load_small(path)
    return 192, times, images


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    assert reader.sha(root / "design.json") == DESIGN
    if a.cmd == "prepare":
        prepare(root)
    elif a.cmd == "supervise":
        assert a.gpu
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = LEASE["32b"]
        reader.supervise(root, list(a.gpu))
    else:
        assert read(root / "protocol.json")["model"] == str(reader.MODEL)
        work(root, archive_loader=archive, reference=read(root / "anchors.json")["mid"])
