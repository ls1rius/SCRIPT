"""Validate per-prefix reserves and compare to the first failure of a global pool."""

import argparse
import heapq
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.replay_quality import Key8, rank, read, reader, write
from script_core.prefix_credits import DIM, HEADER, LIMIT, SMALL, SPARE, CreditBank
from script_core.quality_codec import EXTRA, LENGTH, LOW, STRIDE

DESIGN = "f73c8ec6e75d4c44a667701b81a76d2dae4963e60248f138b9eae85ee26a434e"
ARMS = ("target", "greedy")


def one(args):
    root, src, folder, prior, k, c, source = args
    ref = read(folder / (k + ".json"))
    path = folder / (k + ".npz")
    assert reader.sha(path) == ref["sha"]
    with np.load(path) as d:
        keys = d["keys"]
        ids = d["ids"]
    f = src / "options" / (k + ".dat")
    meta = read(f.with_suffix(".json"))
    assert reader.sha(f) == meta["sha"] and meta["ids"] == ids.tolist()
    states = [CreditBank(prior), CreditBank(None)]
    upgrades = [set(), set()]
    peak = [0, 0]
    count = [0, 0]
    naive = {}
    fail = None
    unsafe = 0
    queue = []
    cursor = 0
    with f.open("rb") as stream:
        for i in range(c["n"]):
            r = -rank(i)
            if len(queue) == 192 and r < queue[0][0]:
                for state in states:
                    state.n += 1
            else:
                drop = None
                if len(queue) == 192:
                    _, drop = heapq.heapreplace(queue, (r, i))
                else:
                    heapq.heappush(queue, (r, i))
                assert ids[cursor] == i
                code = keys[cursor].tobytes()
                buf = stream.read(STRIDE)
                mid = buf[LOW:-EXTRA]
                high = buf[-EXTRA:]
                stamp, n = HEADER.unpack_from(mid)
                m = LENGTH.unpack_from(high)[0]
                assert stamp // 1000 == i and n <= SMALL - 8 - DIM
                ordered = [j for _, j in sorted(queue, reverse=True)]
                if fail is None:
                    naive.pop(drop, None)
                    free = LIMIT - 4 - sum(naive.values())
                    if n + 8 + DIM > free:
                        fail = {"at": i, "shortfall": int(n + 8 + DIM - free)}
                    else:
                        naive[i] = 8 + DIM + (m if m + 8 + DIM <= free else n)
                        unsafe += int(
                            np.any(
                                np.cumsum([naive[j] - SMALL for j in ordered]) > SPARE
                            )
                        )
                for a, state in enumerate(states):
                    assert state.n == i
                    maximum, take = state.replay(mid, high, code)
                    upgrades[a].discard(drop)
                    if take:
                        upgrades[a].add(i)
                        count[a] += 1
                    costs = np.array([len(state.records[j]) for j in ordered])
                    assert state.records.keys() == set(ordered)
                    room = SPARE - np.cumsum(costs - SMALL)
                    assert room.min() >= 0 and maximum >= SMALL
                    # Try one more byte than the cap at the actual insertion rank.
                    pos = ordered.index(i)
                    assert costs[pos] + room[pos:].min() == maximum
                    assert state.size <= LIMIT
                    peak[a] = max(peak[a], state.size)
                cursor += 1
            if (i + 1) % 300 == 0:
                for a, state in enumerate(states):
                    data = state.dump()
                    states[a] = CreditBank.restore(data, state.prior)
                    assert states[a].dump() == data
        assert not stream.read(1) and cursor == len(ids)
    old = Path(source) / (k + ".key8")
    assert reader.sha(old) == c["old"]
    b = Key8.restore(old.read_bytes())
    out = {"n": c["n"], "calls": cursor, "first_failure": fail, "unsafe": unsafe}
    for a, tag in enumerate(ARMS):
        data = states[a].dump()
        bank = CreditBank.restore(data)
        assert bank.times() == b.times() and np.array_equal(bank.matrix(), b.matrix())
        dest = root / tag / k
        dest.write_bytes(data)
        out[tag] = {
            "sha": reader.sha(dest),
            "peak": peak[a],
            "size": len(data),
            "accepted": count[a],
            "upgraded": [j in upgrades[a] for j in bank.records],
        }
    return k, out


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    src = (ROOT / read(root / "design.json")["source"]).resolve()
    prev = read(src / "replay.json")
    assert prev["complete"] and reader.sha(src / "prior.npy") == prev["prior"]
    prior = np.load(src / "prior.npy")
    for a in ARMS:
        (root / a).mkdir(exist_ok=True)
    jobs = []
    for d in sorted(src.glob("gpu-*")):
        reader.clean.verify(d)
        p = read(d / "protocol.json")
        jobs.extend(
            (root, src, d / "shards/s0", prior, k, c, p["source"])
            for k, c in p["cases"].items()
        )
    result = {}
    with ProcessPoolExecutor(12) as pool:
        for fut in as_completed([pool.submit(one, j) for j in jobs]):
            k, rec = fut.result()
            result[k] = rec
            write(
                root / "progress.json",
                {"at": reader.now(), "completed": len(result), "planned": 83},
            )
    assert (
        len(result) == 83
        and sum(r["calls"] for r in result.values()) == 63242
        and sum(r["n"] for r in result.values()) == 340416
    )
    write(
        root / "replay.json", {"at": reader.now(), "complete": True, "records": result}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
