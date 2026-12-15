"""Integer-verifiable dual upper bound on the number of skipped visual encodings."""

import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_recent_defer import BASE, LIMIT, read, reader, schedule, write
from script.run_recent_defer import CAPS

UNIT = 1 << 40


def instances(sizes, drops, stops, limit=LIMIT):
    n = len(sizes)
    if not stops or min(stops) < 1 or max(stops) != n or len(drops) < n:
        raise ValueError("require final flush and all drops")
    ends = [n] * n
    rooms = []
    used = BASE
    for i, (raw, keyed) in enumerate(sizes):
        j = drops[i]
        if j is not None:
            used -= min(sizes[j])
            ends[j] = i
        used += min(raw, keyed)
        rooms.append(limit - used)
    assert min(rooms) >= 0
    start = 0
    for stop in sorted(stops):
        items = [
            (i - start, ends[i] - start, max(0, sizes[i][0] - sizes[i][1]))
            for i in range(start, stop)
            if ends[i] < stop
        ]
        # Packets live at the previous query cannot be skipped, even if evicted now.
        yield rooms[start:stop], items
        start = stop


def certificate(rooms, items, cap):
    if not items:
        return []
    n = len(rooms)
    rows = []
    cols = []
    data = []
    for j, (a, b, size) in enumerate(items):
        for t in range(a, b):
            rows.extend((t, n + t))
            cols.extend((j, j))
            data.extend((size / 8192, 1))
    matrix = coo_matrix((data, (rows, cols)), shape=(2 * n, len(items))).tocsc()
    b = np.r_[np.asarray(rooms) / 8192, np.full(n, cap)]
    opt = linprog(
        -np.ones(len(items)), A_ub=matrix, b_ub=b, bounds=(0, 1), method="highs-ds"
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    # Round up the prices. Feasibility of the resulting bound is rechecked using only integers.
    prices = -opt.ineqlin.marginals
    result = []
    for t in range(n):
        px = max(0, math.ceil(prices[t] * UNIT / 8192))
        pc = max(0, math.ceil(prices[n + t] * UNIT))
        if px or pc:
            result.append([t, px, pc])
    return result


def verify(rooms, items, cap, prices):
    cost = 0
    val = {}
    for t, px, pc in prices:
        if not all(type(x) is int for x in (t, px, pc)) or not (
            0 <= t < len(rooms) and px >= 0 and pc >= 0 and t not in val
        ):
            raise ValueError("invalid dual certificate")
        val[t] = (px, pc)
        cost += px * rooms[t] + pc * cap
    for a, b, size in items:
        covered = 0
        for t in range(a, b):
            px, pc = val.get(t, (0, 0))
            covered += px * size + pc
        cost += max(0, UNIT - covered)
    return cost // UNIT


def work(args):
    root, key, w, n, stops, drops = args
    sizes = read(root / (key + ".json"))["sizes"]
    assert n == len(sizes)
    dual = []
    for rooms, items in instances(sizes, drops, stops):
        prices = certificate(rooms, items, CAPS[w])
        skip = verify(rooms, items, CAPS[w], prices)
        assert skip <= len(items)
        dual.append({"prices": prices, "max_skip": skip})
    return key, dual


def run(root, src, check):
    hashes = read(root / "lengths.json")
    for w, cap in CAPS.items():
        path = root / f"dual-{w}.json"
        cases = read(src / f"gpu-{w}/cases.json")
        assert all(reader.sha(root / (k + ".json")) == sha for k, sha in hashes.items())
        horizon = max(v["n"] for v in cases.values())
        drops = schedule(horizon, w)
        stops = {
            k: {q["start"] + lag for q in v["asks"].values() for lag in (0, 570)}
            | {v["n"]}
            for k, v in cases.items()
        }
        if not check:
            with ProcessPoolExecutor(3) as pool:
                dual = dict(
                    pool.map(
                        work,
                        [
                            (root, k, w, v["n"], stops[k], drops)
                            for k, v in cases.items()
                        ],
                    )
                )
            write(path, dual)
        dual = read(path)
        records = {}
        sim = read(root / "caps.json")["results"][str(w)]["rows"]
        for k, v in cases.items():
            sizes = read(root / (k + ".json"))["sizes"]
            assert len(sizes) == v["n"] and len(dual[k]) == len(stops[k])
            upper = 0
            for (rooms, items), proof in zip(
                instances(sizes, drops, stops[k]), dual[k], strict=True
            ):
                amt = verify(rooms, items, cap, proof["prices"])
                assert amt == proof["max_skip"]
                upper += amt
            stats = sim[k][f"longest_{cap}"]["totals"]
            lower = len(sizes) - upper
            assert stats["encoded"] >= lower
            records[k] = {
                "lower": lower,
                "encoded": stats["encoded"],
                "inputs": stats["inputs"],
            }
        totals = {
            a: sum(r[a] for r in records.values())
            for a in ("lower", "encoded", "inputs")
        }
        print(w, totals, flush=True)
        write(
            root / f"bounds-{w}.json",
            {
                "totals": totals,
                "records": records,
                "cap": cap,
                "unit": UNIT,
                "proof": reader.sha(path),
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.out.resolve(), a.src.resolve(), a.check)
