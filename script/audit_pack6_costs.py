"""Image-input and batch counts from arrival lengths. No timing extrapolation."""

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_online_pilot import read, write
from script_core.clock_query import target
from script_core.key_schedule import arrivals


def simulate(events, n, stops):
    if n < 192 or any(s < 192 or s > n for s in stops) or len(set(stops)) != len(stops):
        raise ValueError("invalid query schedule")
    evict = {t: v for t, v in events if t <= n}
    todo = set()
    stops = set(stops)
    lost = pre = real = paid = 0
    for i in sorted(stops | evict.keys()):
        if i in evict:
            if evict[i] in todo:
                todo.remove(evict[i])
                lost += 1
            todo.add(i - 1)
            if len(todo) == 4:
                pre += 4
                todo.clear()
        if i in stops and todo:
            paid += 4
            real += len(todo)
            todo.clear()
    assert pre + real + lost + len(todo) == len(evict)
    return Counter(
        key8=len(evict),
        scan=192 * len(stops),
        mix6=pre + paid,
        write=pre,
        read=paid,
        duplicates=paid - real,
        evicted=lost,
        queries=len(stops),
        pending=len(todo),
        videos=1,
        lower_than_scan=int(pre + paid < 192 * len(stops)),
    )


def run(costs, source, prior):
    lengths = read(costs)["horizons"]
    events = list(arrivals(max(lengths.values()), 192))
    metadata = read(source / "protocol.json")
    q = read(source / "queries.json")
    assert len(lengths) == 103 and len(q) == 83 and sum(map(len, q.values())) == 1274
    results = {}
    for label, group in [
        ("all", lengths),
        ("test", q),
        ("tapes", [v["key"] for v in metadata["captures"]]),
    ]:
        results[label] = {}
        for mode in ("end", 1200, 600, 300, 150, 60):
            agg = Counter()
            for k in group:
                n = lengths[k]
                stops = (
                    {n}
                    if mode == "end"
                    else {192, *(i for i in range(mode, n, mode) if i >= 192), n}
                )
                agg.update(simulate(events, n, stops))
            agg.update(
                {"mix6_calls": agg["mix6"] // 4, "scan_calls": agg["scan"] // 16}
            )
            results[label][str(mode)] = dict(agg)
    stats = read(prior / "report.json")["counts"]
    for mode, arm in [("300", "pad_sparse"), ("150", "pad_dense")]:
        rec = results["tapes"][mode]
        for a, b in [
            ("mix6", "encodes"),
            ("read", "read_encodes"),
            ("evicted", "lost"),
            ("mix6_calls", "calls"),
            ("queries", "queries"),
        ]:
            assert rec[a] == stats[arm][b]
    assert results["test"]["end"]["key8"] == 63242
    endpoint = Counter()
    for k, qs in q.items():
        count = sum(target(s) is None for s in qs.values())
        row = simulate(events, lengths[k], {lengths[k]} if count else set())
        row.update(
            {
                "semantic": count,
                "independent_scan": count * 192,
                "clock": len(qs) - count,
            }
        )
        endpoint.update(row)
    assert endpoint["clock"] == 178 and endpoint["semantic"] == 1096
    return dict(results, routed_end=dict(endpoint))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("costs", "source", "prior", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    x = run(a.costs, a.source, a.prior)
    write(a.out, x)
    print(x["test"], x["routed_end"])
