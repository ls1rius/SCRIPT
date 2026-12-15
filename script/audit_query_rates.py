"""Expected query cost without write-back, and stronger explicit write-back controls."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_online_pilot import read, write
from script_core.key_schedule import arrivals, choose, simulate

K = 192
B = 16


def curve(events, limit, horizon):
    v = np.zeros((horizon + 1, 2), int)
    if limit == K:
        v[:, 1] = K
        return v
    data = list(simulate(events, K, limit, B, "durable"))
    a = np.array(data)
    positions = np.searchsorted(a[:, 0], np.arange(1, horizon + 1), side="right") - 1
    v[1:, 0] = a[positions, 1]
    v[1:, 1] = (a[positions, 2] + B - 1) // B * B
    return v


def periodic(events, n, limit, probes, writeback, policy="durable"):
    missing = set()
    indices = {t: k for t, k in events if t <= n}
    w = q = peak = real = 0
    for t in sorted(set(indices) | set(probes)):
        if t in indices:
            missing.discard(indices[t])
            missing.add(t - 1)
            ids = choose(missing, limit, B, policy)
            missing.difference_update(ids)
            w += len(ids)
        if t in probes:
            real += len(missing)
            extra = ((len(missing) + B - 1) // B) * B
            q += extra
            peak = max(peak, extra)
            if writeback:
                missing.clear()
    return np.array([w, q, w + q, peak, real])


def compare(lengths):
    top = max(lengths)
    assert min(lengths) > K
    events = list(arrivals(top, K))
    ends = np.array(lengths)
    costs = {}
    periodic_cost = {}
    for lim in [15, 31, 47, 63, 95, 127, 159, 175, 192]:
        x = curve(events, lim, top)
        base = int(x[ends, :].sum())
        prefix = np.cumsum(x[:, 1])
        rate = float(((prefix[ends - 1] - prefix[K - 1]) / (ends - K)).sum())
        costs[str(lim)] = {"end_only": base, "per_extra_probe": rate}
        for seconds in [60, 300, 900, 1800]:
            for cache in [True, False]:
                totals = []
                checks = 0
                for n in ends:
                    probes = {K, *range(seconds, n + 1, seconds), int(n)}
                    probes = {i for i in probes if i >= K}
                    checks += len(probes)
                    z = periodic(events, n, lim, probes, cache)
                    if not cache:
                        assert z[2] == x[n, 0] + x[list(probes), 1].sum()
                    totals.append(z)
                a = np.stack(totals)
                periodic_cost.setdefault(str(seconds), {}).setdefault(
                    "writeback" if cache else "scratch", {}
                )[str(lim)] = {
                    "probes": checks,
                    "write": int(a[:, 0].sum()),
                    "probe": int(a[:, 1].sum()),
                    "total": int(a[:, 2].sum()),
                    "peak": int(a[:, 3].max()),
                    "unpadded": int(a[:, 4].sum()),
                }
    point = (costs["15"]["end_only"] - costs["31"]["end_only"]) / (
        costs["31"]["per_extra_probe"] - costs["15"]["per_extra_probe"]
    )

    def best(q):
        return min(
            costs, key=lambda k: costs[k]["end_only"] + q * costs[k]["per_extra_probe"]
        )

    intervals = {
        str(q): best(q) for q in range(101) if q == 0 or best(q) != best(q - 1)
    }
    return {
        "n": len(lengths),
        "cost": costs,
        "extra_probe_crossover_15_31": point,
        "best_starting_at": intervals,
        "periodic": periodic_cost,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    d = p.parse_args().study
    n = read(d / "costs.json")["horizons"]
    result = {}
    for name, values in [
        ("all", n.values()),
        ("two", [n[k] for k in ["Aiem1w_TvaA", "KLIa2UaE2KE"]]),
    ]:
        item = compare(list(values))
        print(name, item["extra_probe_crossover_15_31"], item["best_starting_at"])
        for t, v in item["periodic"].items():
            print(
                t,
                {
                    k: [z[str(limit)]["total"] for limit in [15, 31, 63, 192]]
                    for k, z in v.items()
                },
            )
        result[name] = item
    write(d / "rates.json", result)
