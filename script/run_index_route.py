"""Test indexed vs scanned archives with common clock routing and untimed inputs."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_inverse_donor import (
    LEASE,
    freeze,
    read,
    reader,
    work,
    write,
)
from script.run_inverse_donor import (
    archive as scan_archive,
)
from script_core.capacity_curve import rotate, top16
from script_core.clock_query import nearest, target
from script_core.packet_key8 import Key8

DESIGN = "1631a1ee5bdd552d6c0f1be6456a3afe3aa8dc19c85d869cd07686cb3f3adb39"
ENTRY = "script/run_index_route.py"
ARMS = {"H": "mid", "S": "compact", "K": "index"}
VIEWS = {
    "N": ("mid", "compact"),
    "F": ("donor64", "donor_compact"),
    "B": ("inv_mid", "inv_compact"),
}


def archive(path):
    if path.name.startswith("index_"):
        bank = Key8.restore(path.read_bytes())
        return 192, bank.times(), [bank.image(j) for j in range(192)]
    return scan_archive(path)


def sources(key, group):
    forward = rotate(key, list(group))
    back = {v: u for u, v in forward.items()}
    if len(group) < 3:
        raise ValueError("need two different donors")
    return {"N": {u: u for u in group}, "F": forward, "B": back}


def route(stem, times, semantic):
    if (
        len(semantic) != 16
        or semantic != sorted(set(semantic))
        or not set(semantic) <= set(times)
    ):
        raise ValueError("bad candidate list")
    clock = target(stem)
    return (clock is not None, nearest(times, clock) if clock is not None else semantic)


def inputs(root, mode):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    src = ROOT / cfg["inv"][mode] / mode
    eq = ROOT / cfg["eq"]
    mid = ROOT / read(eq / "design.json")["mid"]
    idx = ROOT / cfg["index"]
    storage = idx / "gpu/shards/s0"
    assert reader.sha(storage / "builds.json") == cfg["index_sha"]
    assert reader.sha(src / "frozen_hashes.json") == cfg["frozen"][mode]
    assert reader.sha(eq / (mode + "_report.json")) == cfg["eq_sha"][mode]
    reader.clean.verify(src)
    assert read(src / "control/queue_status.json")["state"] == "complete"
    back = read(src / "queries.json")
    anchors = read(src / "anchors.json")
    builds = read(storage / "builds.json")
    indexed = {}
    for i in range(3):
        part = idx / f"part-{i}"
        reader.clean.verify(part)
        for k, g in read(part / "queries.json").items():
            assert k not in indexed
            indexed[k] = g
    assert len(indexed) == 83
    banks = {}
    jobs = {}
    for tag in ("mid_control", "compact_control"):
        jobs[tag] = back[tag]
        banks[tag] = (src / "banks" / tag).resolve(strict=True)
    phase = {p: {} for p in ("N", "X", "F", "B")}
    plans = {}
    for part in range(2):
        a = mid / f"{mode}-{part}"
        b = eq / f"{mode}-{part}"
        for d in (a, b):
            reader.clean.verify(d)
            assert read(d / "control/queue_status.json")["state"] == "complete"
        high = read(a / "queries.json")
        low = read(b / "queries.json")
        low.pop("_control64")
        assert high.keys() == low.keys()
        for k, g in high.items():
            ref = indexed.pop(k)
            paths = {
                t: (src / "banks" / (ARMS[t] + "_video_" + k)).resolve(strict=True)
                for t in ("H", "S")
            }
            paths["K"] = storage / (k + ".key8")
            assert reader.sha(paths["K"]) == builds[k]["sha"]
            assert [paths[t].stat().st_size for t in "HSK"] == [
                1048580,
                1048516,
                1048516,
            ]
            keybank = Key8.restore(paths["K"].read_bytes())
            times = {"K": keybank.times()}
            times["H"] = archive(src / "banks" / ("mid_video_" + k))[1]
            times["S"] = archive(src / "banks" / ("compact_video_" + k))[1]
            scores = read(storage / (k + ".json"))
            assert times["S"] == times["K"] == scores["times"] and set(
                times["H"]
            ) <= set(times["K"])
            assert ref.keys() == g.keys() == low[k].keys() and scores["uids"] == list(
                ref
            )
            rows = {}
            for i, (u, q) in enumerate(ref.items()):
                assert q["prompt"] == g[u]["prompt"] == low[k][u]["prompt"]
                assert q["query"] == q["prompt"].split("(A)")[0].strip()
                semantic = {
                    "H": g[u]["views"]["mid"],
                    "S": low[k][u]["views"]["compact"],
                    "K": q["selections"]["key8"],
                }
                assert semantic["K"] == top16(times["K"], scores["key8"][i], range(192))
                routed = {}
                for t in ARMS:
                    clock, routed[t] = route(q["query"], times[t], semantic[t])
                rows[u] = {
                    "key": k,
                    "clock": clock,
                    "prompt": q["prompt"],
                    "semantic": semantic,
                    "routed": routed,
                    "part": part,
                    "assign": {},
                }
            for direction, assignment in sources(k, g).items():
                for u, v in assignment.items():
                    dst, donor = rows[u], rows[v]
                    dst["assign"][direction] = v
                    for j, (t, name) in enumerate(ARMS.items()):
                        if t != "K":
                            if direction == "B":
                                prev = back[name + "_video_" + k][name + "_" + u]
                                assert prev["prompt"] == dst["prompt"]
                                view = prev["views"]["inverse"]
                            else:
                                view = (g if t == "H" else low[k])[u]["views"][
                                    VIEWS[direction][j]
                                ]
                            assert view == donor["semantic"][t]
                            if not donor["clock"]:
                                continue
                        key = name + "_" + direction + "_" + k
                        uid = t + direction + "_" + u
                        phase[direction].setdefault(key, {})[uid] = {
                            "prompt": dst["prompt"],
                            "views": {"read": donor["routed"][t]},
                        }
                        banks[key] = paths[t]
                    if direction == "N" and dst["clock"]:
                        key = "index_X_" + k
                        phase["X"].setdefault(key, {})["KX_" + u] = {
                            "prompt": dst["prompt"],
                            "views": {"read": dst["semantic"]["K"]},
                        }
                        banks[key] = paths["K"]
            assert not plans.keys() & rows.keys()
            plans.update(rows)
    assert (
        len(plans) == 1274
        and sum(z["clock"] for z in plans.values()) == 178
        and not indexed
    )
    for value in phase.values():
        jobs.update(value)
    assert {p: sum(map(len, z.values())) for p, z in phase.items()} == {
        "N": 1630,
        "X": 178,
        "F": 1630,
        "B": 1630,
    }
    assert (
        len({u for g in jobs.values() for u in g})
        == sum(map(len, jobs.values()))
        == 5070
    )
    assert banks.keys() == jobs.keys()
    return jobs, banks, plans, anchors


def prepare(root, mode):
    jobs, banks, plans, anchors = inputs(root, mode)
    d = root / mode
    (d / "banks").mkdir(parents=True)
    for k, path in banks.items():
        (d / "banks" / k).symlink_to(path.resolve(strict=True))
    for f, o in (("anchors", anchors), ("queries", jobs), ("routes", plans)):
        write(d / (f + ".json"), o)
    if mode == "32b" and (root / "7b/queries.json").exists():
        assert jobs == read(root / "7b/queries.json") and plans == read(
            root / "7b/routes.json"
        )
    write(
        d / "protocol.json",
        {
            "at": reader.now(),
            "size": mode,
            "lease": LEASE[mode],
            "questions": 5070,
            "own": 1810,
            "model": str(reader.MODEL if mode == "32b" else reader.MODEL_7B),
        },
    )
    freeze(d, design=DESIGN)
    print("prepared", mode, len(plans), len(jobs), flush=True)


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
        cfg = read(d / "protocol.json")
        m = cfg["size"]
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
            assert str(reader.MODEL) == cfg["model"]
            work(
                d,
                per_gpu="18GiB" if m == "7b" else "69GiB",
                reference=read(d / "anchors.json")["mid"],
                archive_loader=archive,
            )
