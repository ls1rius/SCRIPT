"""Offline factual and flank-substitution study on known opportunities for co-retention."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_coupling import LEASE, archive, freeze, read, reader, work, write
from script_core.endpoint_pairs import Endpoints, stamp
from script_core.sealed_index import decode

DESIGN = "50e475b2023d0c4539a53dc3249da3ed86964110724aac37ec366c325e005ee0"
ENTRY = "script/run_lv_two.py"


def views(times, j):
    if len(times) != 192 or sorted(set(times)) != times or not 0 < j < 190:
        raise ValueError("flanks")
    mapping = dict(zip("LABR", times[j - 1 : j + 3], strict=True))
    rem = times[: j - 1] + times[j + 3 :]
    context = [rem[(2 * i + 1) * len(rem) // 28] for i in range(14)]
    output = {
        a: sorted(context + [mapping[x] for x in a]) for a in ("AB", "LR", "AR", "LB")
    }
    for a, b, c, d in zip(*output.values(), strict=True):
        assert sorted((a, b)) == sorted((c, d))
    return output


def load(path):
    if path.name.startswith("index_"):
        return archive(path)
    packets = Endpoints.restore(path.read_bytes()).entries()
    return (
        len(packets),
        [stamp(p) / 1000 for p in packets],
        [decode(p[8:]) for p in packets],
    )


def inputs(root):
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    for key in ("report", "replay"):
        assert reader.sha(src / (key + ".json")) == cfg[key]
    info = read(src / "design.json")
    old = ROOT / info["route"]
    route = read(old / "7b/routes.json")
    ann = ROOT / info["locations"]
    assert reader.sha(ann) == info["sha"]
    bounds = {r["uid"]: r["interval"] for r in read(ann)["rows"]}
    meta = read(src / "replay.json")
    jobs = {}
    banks = {}
    cases = {}
    excluded = []
    gate = None
    for r in read(src / "report.json")["rows"]:
        if not r["learned"]["trade"]:
            continue
        u, k = r["uid"], r["key"]
        lo, hi = bounds[u]
        prompt = route[u]["prompt"]
        assert not route[u]["clock"] and route[u]["key"] == k
        found = []
        for m in ("P0", "P1"):
            t = [x / 1000 for x in meta[k]["arms"][m]["times"]]
            inside = [i for i, x in enumerate(t) if lo <= x < hi]
            if inside:
                found.append((m, t, inside))
        ((mode, t, ij),) = found
        j, h = ij
        assert h == j + 1 and j % 2 == 0
        if j in (0, 190):
            excluded.append(u)
            continue
        if not gate:
            a = read(old / "7b/shards/s0" / ("KN_" + u + ".json"))["read"]
            seq = route[u]["routed"]["K"]
            assert seq == a["presentation"]
            gate = {"uid": "anchor", "times": seq, "raw": a["raw"]}
            idx = ROOT / read(old / "design.json")["index"] / "gpu/shards/s0"
            jobs["index_gate"] = {
                "anchor": {"prompt": prompt, "views": {"matched": seq}}
            }
            banks["index_gate"] = idx / (k + ".key8")
        name = k + "." + mode
        path = src / "results" / name
        assert reader.sha(path) == meta[k]["arms"][mode]["sha"]
        banks[name] = path
        jobs.setdefault(name, {})[u] = {"prompt": prompt, "views": views(t, j)}
        cases[u] = {
            "key": k,
            "bank": mode,
            "j": j,
            "bounds": [lo, hi],
            "times": t[j - 1 : j + 3],
        }
    assert len(cases) == 98 and len(excluded) == 7
    return jobs, banks, cases, gate, excluded


def prepare(root):
    jobs, banks, cases, gate, excluded = inputs(root)
    d = root / "7b"
    (d / "banks").mkdir(parents=True)
    for name, p in banks.items():
        (d / "banks" / name).symlink_to(p.resolve(strict=True))
    for f, o in [
        ("queries", jobs),
        ("cases", cases),
        ("reference", gate),
        ("excluded", excluded),
    ]:
        write(d / (f + ".json"), o)
    write(
        d / "protocol.json",
        {
            "at": reader.now(),
            "model": str(reader.MODEL_7B),
            "questions": 99,
            "lease": LEASE["7b"],
        },
    )
    freeze(d, design=DESIGN)
    print("ready", len(cases), len({r["key"] for r in cases.values()}), flush=True)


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
        reader.ROOT = d / "runtime"
        reader.ENTRY = ENTRY
        reader.supervise(d, list(a.gpu))
    else:
        reader.MODEL = reader.MODEL_7B
        assert str(reader.MODEL) == read(d / "protocol.json")["model"]
        work(
            d,
            per_gpu="18GiB",
            reference=read(d / "reference.json"),
            archive_loader=load,
        )
