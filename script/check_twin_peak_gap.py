"""Causal policy screen using sealed arrival metadata only."""

import sys, math, itertools
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_linked import read, write, reader
from script_core.twin_luma_small import Luma
from script.check_twin_link_bound import stab
from script.report_lv_change_pairs import test
from script.report_twin_ledger import normalized


def utility(items):
    t = [i for i, s in items]
    return math.prod(s + 1 for i, s in items) * math.prod(
        min(8, y - x) for x, y in zip(t, t[1:])
    ), tuple(-i for i in t)


def key(item):
    return item[1], -item[0]


def replay(obj):
    keep = {a: [] for a in "KMF"}
    trace = {a: [] for a in keep}
    for lo in range(1, obj.header[5], 4):
        incoming = max(
            ((i - 1, obj.at(i)[1]) for i in range(lo, min(lo + 4, obj.header[5]))),
            key=key,
        )
        accept = len(keep["K"]) < 3 or key(incoming) > min(map(key, keep["K"]))
        for a in keep:
            if a != "F" and not accept:
                continue
            pool = keep[a] + [incoming]
            if len(pool) < 4:
                chosen = pool
            elif a == "K":
                chosen = [v for v in pool if v != min(pool, key=key)]
            else:
                strongest = max(pool, key=key)
                chosen = list(
                    max(
                        (
                            z
                            for z in itertools.combinations(pool, 3)
                            if strongest in z and (a == "F" or incoming in z)
                        ),
                        key=utility,
                    )
                )
            if incoming in chosen:
                trace[a].append(incoming[0])
            keep[a] = chosen
        assert len({max(x, key=key) for x in keep.values()}) == 1
    assert trace["K"] == trace["M"]
    return {
        a: [i for i, s in sorted(v, key=key, reverse=True)] for a, v in keep.items()
    }, trace


def run(d):
    assert (
        reader.sha(d / "design.json")
        == "a57a853a4437de94e37d84aa267a7544c94afd9c97fac95449b4d83de4e312a6"
    )
    cfg = read(d / "design.json")
    for f, v in cfg["hashes"].items():
        assert reader.sha(ROOT / f) == v
    source = ROOT / cfg["source"]
    s = ROOT / cfg["luma"]
    sealed = read(source / "sealed.json")["results"]
    prior = read(s / "records.json")
    audit = read(source / "audit.json")
    cases = read(source / "7b/cases.json")
    path = ROOT / cfg["bound"] / "report.json"
    assert reader.sha(path) == cfg["bound_sha"]
    bound = {r["uid"]: r for r in read(path)["rows"]}
    branches = {}
    writes = Counter()
    changed = Counter()
    for k, v in sealed.items():
        f = s / "states" / (k + "_four")
        assert reader.sha(f) == prior[k]["arms"]["four"]["sha"]
        peaks, trace = replay(Luma.restore(f.read_bytes()))
        assert peaks["K"] == v["peaks"] and len(trace["K"]) == v["writes"]
        for a in peaks:
            writes[a] += len(trace[a])
            changed[a] += peaks[a] != peaks["K"]
        branches[k] = dict(peaks=peaks, trace=trace)
    results = {}
    for task, ms in itertools.product(("HSR", "EOR"), (0, 125)):
        rows = []
        for u, r in bound.items():
            if task != r["task"]:
                continue
            row = dict(uid=u, stem=normalized(cases[u + "_A"]))
            for a in "KMF":
                for mode in ("oracle", "PL"):
                    flags = []
                    for b in "AB":
                        k = u + "_" + b
                        peaks = branches[k]["peaks"][a]
                        pts = (
                            [i / 4 for i in peaks[:2]]
                            if mode == "PL"
                            else [(i + j) / 4 for i in peaks for j in range(2)]
                        )
                        iv = [
                            (l - ms / 1000, h + ms / 1000)
                            for l, h in audit[k]["intervals"]
                        ]
                        w = stab(iv, pts)
                        flag = bool(w and len(w) <= 2)
                        if a == "K":
                            assert flag == bool(
                                r["witness"][b][str(ms)][
                                    "PL" if mode == "PL" else "retained"
                                ]
                            )
                        flags.append(flag)
                    row[a + mode] = int(all(flags))
            rows.append(row)
        totals = {
            a: sum(r[a] for r in rows) for a in rows[0] if a not in ("uid", "stem")
        }
        stat = test(
            [r["stem"] for r in rows], [r["Moracle"] - r["Koracle"] for r in rows]
        )
        print(task, ms, totals, stat["gain"], stat["loss"], stat["p"], stat["ci"])
        results[task + str(ms)] = dict(rows=rows, totals=totals, stat=stat)
    print(writes, changed)
    write(
        d / "report.json",
        dict(results=results, branches=branches, writes=writes, changed=changed),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
