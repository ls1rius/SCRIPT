"""Packet audit on all final caches, actual tapes and a payload stress test."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_online_pilot import read, reader, write
from script_core.live_index import tape
from script_core.reserved_index import (
    BLOCK,
    COUNT,
    FLOOR,
    HEADER,
    POOL,
    STATIC,
    ReservedIndex,
    budget,
    fit,
)
from script_core.sealed_index import DIM, DTYPE, Index, decode


def fill(packets):
    lengths = []
    changes = 0
    for p in packets:
        q = fit(p, budget(lengths))
        lengths.append(len(q))
        changes += q != p
    assert len(lengths) == COUNT and sum(max(n, FLOOR) for n in lengths) <= POOL
    return {
        "exceeds_static": sum(len(p) > STATIC for p in packets),
        "changes": changes,
        "original": sum(map(len, packets)),
        "new": sum(lengths),
    }


def replay(stream):
    def dummy(images):
        return np.zeros((len(images), DIM), dtype=DTYPE)

    state = ReservedIndex()
    changed = admitted = above = maximum = 0
    error = 0.0
    for n, p in enumerate(stream, 1):
        state.push(p, dummy)
        if p:
            admitted += 1
            above += len(p) > STATIC
            retained = state.records[n - 1]
            if p != retained:
                changed += 1
                a, b = [np.asarray(decode(v[8:]), dtype=float) for v in [p, retained]]
                error += float(np.mean((a - b) ** 2))
        maximum = max(maximum, state.size + len(state.pending) * BLOCK)
        if n in (192, 217, 439) or n > 439 and (n - 439) % 300 == 0:
            state.retrieve_keys(dummy, writeback=True)
            state = ReservedIndex.restore(state.dump())
    return {
        "arrivals": state.n,
        "admissions": admitted,
        "changes": changed,
        "original_above_static": above,
        "peak_all_keys": maximum,
        "mean_pixel_mse": error / admitted,
    }


def run(src, live):
    builds = read(src / "shards/s0/builds.json")
    finals = {}
    largest = []
    for key, v in builds.items():
        f = src / "index" / (key + ".idx")
        assert reader.sha(f) == v["sha"]
        with f.open("rb") as h:
            index = Index(h)
            packets = []
            for i in range(COUNT):
                t, p = index.record(i)
                packets.append(HEADER.pack(t, len(p)) + p)
            finals[key] = fill(packets)
            largest = sorted(largest + packets, key=len, reverse=True)[:COUNT]
    actual = {}
    for v in read(live / "protocol.json")["captures"]:
        f = live / "tapes" / v["key"]
        assert reader.sha(f) == v["sha"]
        with f.open("rb") as h:
            actual[v["key"]] = replay(tape(h))
    assert len(finals) == 103 and len(actual) == 2
    pressure = replay(
        HEADER.pack(i * 1000, len(p) - 8) + p[8:] for i, p in enumerate(largest)
    )
    return {
        "at": reader.now(),
        "pool": POOL,
        "static": STATIC,
        "floor": FLOOR,
        "final": {
            k: sum(z[k] for z in finals.values()) for k in ("changes", "exceeds_static")
        },
        "actual": actual,
        "stress": pressure,
        "per_video": finals,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["index", "live", "out"]:
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    d = run(a.index, a.live)
    write(a.out, d)
    print({k: v for k, v in d.items() if k != "per_video"})
