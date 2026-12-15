"""Identical untimed order interventions under exact and approximate early retention."""

import argparse
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_early_bytes import stream
from script.run_capacity_scale import freeze
from script.run_twin_factor import GROUPS, orders, pilot, read, reader, write
from script_core.early_memory import advance, demand, spread

DESIGN = "441f89e5d207e7b309d68b75a4b6004d6f3087c1ae4611f86270608f96f44f4c"
ENTRY = "script/run_twin_capacity_order.py"
ARMS = ["EN", "EB", "AN", "AB"]
LEASE = {"7b": 21504, "32b": 71680}


@lru_cache(None)
def policy(n):
    if n < 1:
        raise ValueError("empty stream")
    exact, approx = policy(n - 1) if n > 1 else ((), ())
    live = tuple(sorted(demand(n)))
    assert len(live) <= 14 and set(live) <= set(exact) | {n - 1}
    return live, tuple(advance(approx, n))


def positions(n):
    # Ascending recurrence avoids deep recursion on long branches.
    if n < 16:
        raise ValueError("short stream")
    for j in range(1, n + 1):
        live, greedy = policy(j)
    e = spread(n, 16)[:8]
    assert set(e) <= set(live)
    return {"E": e, "A": list(greedy)}


def arms(indices):
    union = sorted(set(indices["E"]) | set(indices["A"]))
    plans = {}
    for tag, seq in indices.items():
        assert seq == sorted(set(seq)) and len(seq) == 8
        p = orders([union.index(i) for i in seq])
        for letter in ("N", "B"):
            plans[tag + letter] = p[letter]
    return union, plans


def prepare(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    src = ROOT / spec["source"]
    assert reader.sha(src / "report.json") == spec["source_sha"]
    folder = root / "readouts"
    folder.mkdir()
    groups = {}
    cases = {}
    previous = {}
    for g in GROUPS:
        d = src / g
        reader.clean.verify(d)
        data = read(d / "cases.json")
        parent = Path(read(d / "protocol.json")["source"])
        original = read(parent / "cases.json")
        groups[g] = read(d / "pilot.json")
        for pair in groups[g]:
            for branch in "AB":
                u = pair + "_" + branch
                assert u not in cases
                c = data[u]
                p = original[u]
                path = d / "frames" / (u + ".npy")
                times = c["times"]
                assert times == p["times"] == sorted(set(times))
                n = p.get("observations", len(times))
                ids = p.get("ordinals", list(range(n)))
                assert len(ids) == len(times) and ids == sorted(set(ids))
                chosen = positions(n)
                union, views = arms(chosen)
                assert [ids[j] for j in c["arms"]["N"]] == chosen["E"]
                if g in GROUPS[:2]:
                    banks = stream(path, times)
                    stored = {
                        a: {i: rgb for i, _, rgb in banks[k].entries()}
                        for a, k in (("E", "first8"), ("A", "demand8"))
                    }
                    for a in ("E", "A"):
                        assert set(chosen[a]) <= set(stored[a])
                    assert list(stored["A"]) == chosen["A"]
                else:
                    assert [ids[j] for j in p["arms"]["demand8"]] == chosen["A"]
                ref = np.load(path, mmap_mode="r", allow_pickle=False)
                assert ref.shape == (len(ids), 196, 336, 3) and ref.dtype == np.uint8
                take = [ids.index(i) for i in union]
                pixels = ref[take]
                if g in GROUPS[:2]:
                    for a in ("E", "A"):
                        for j in chosen[a]:
                            assert pixels[union.index(j)].tobytes() == stored[a][j]
                np.save(folder / (u + ".npy"), pixels, allow_pickle=False)
                cases[u] = {
                    "question": c["question"],
                    "options": c["options"],
                    "times": [times[j] for j in take],
                    "ordinals": union,
                    "n": n,
                    "arms": views,
                    "untimed": ARMS,
                    "clock": {a: sorted(v) for a, v in views.items()},
                }
                saved = read(d / "shards/s0" / (u + ".json"))
                previous[u] = {"E" + a: saved[a] for a in ("N", "B")}
        print(g, len(cases), flush=True)
    assert len(cases) == 700
    write(root / "groups.json", groups)
    for mode, size in LEASE.items():
        d = root / mode
        (d / "frames").mkdir(parents=True)
        for u in cases:
            (d / "frames" / (u + ".npy")).symlink_to(folder / (u + ".npy"))
        tasks = {
            u: dict(q, archived=previous[u]) if mode == "7b" else q
            for u, q in cases.items()
        }
        write(d / "cases.json", tasks)
        write(d / "groups.json", groups)
        write(
            d / "protocol.json",
            {
                "at": reader.now(),
                "size": mode,
                "lease": size,
                "model": str(reader.MODEL_7B if mode == "7b" else reader.MODEL),
                "questions": 700,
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
    d = a.out.resolve()
    assert reader.sha(d / "design.json") == DESIGN
    if a.cmd == "prepare":
        prepare(d)
    else:
        plan = read(d / "protocol.json")
        mode = plan["size"]
        assert plan["model"] == str(reader.MODEL if mode == "32b" else reader.MODEL_7B)
        if a.cmd == "supervise":
            assert a.gpu
            reader.ROOT = d / "runtime"
            reader.ENTRY = ENTRY
            reader.GPU_COUNT = 1
            reader.LEASE_MIB = LEASE[mode]
            reader.supervise(d, list(a.gpu))
        else:
            reader.clean.verify(d)
            os.environ["VIDEOAGENT_LEASES_MIB"] = str(LEASE[mode])
            pilot.work(d, ARMS, large=mode == "32b")
