"""Question-blind ordinal replay. No source pictures or features of evicted slots."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand import sources, read, write, reader, Expanded, COUNT, spread
from script_core.lv_mixed import change
from script.report_lv_change_pairs import test


def replay(lengths):
    pins = {
        k: {0} | set(range(offset, offset + 128, 16))
        for k, offset in zip("ABC", [8, 4, 520])
    }
    live = {k: set() for k in "UABC"}
    snapshots = {}
    count = 0
    for i in range(max(lengths)):
        v = change(i, COUNT)
        if v is not None:
            count += 1
            for k, s in live.items():
                if len(s) == COUNT:
                    protected = pins.get(k, {0})
                    victim = (
                        v
                        if v in s and v not in protected
                        else min(s - protected, key=lambda t: (abs(t - v), t))
                    )
                    if k == "U":
                        assert victim == v
                    s.remove(victim)
                s.add(i)
                assert len(s) == min(i + 1, COUNT) and 0 in s
        if i + 1 in lengths:
            assert sorted(live["U"]) == spread(i + 1, COUNT)
            snapshots[i + 1] = dict(
                writes=count, ids={k: sorted(s) for k, s in live.items()}
            )
    return snapshots


def run(d):
    cfg = read(d / "design.json")
    src = ROOT / cfg["source"]
    _, _, dense = sources(src)
    entries = read(src / "sealed.json")["results"]
    states = replay({v["n"] for v in entries.values()})
    times = {}
    for k, v in entries.items():
        path = src / "states" / k
        assert reader.sha(path) == v["sha"]
        obj = Expanded.restore(path.read_bytes())
        g = states[v["n"]]
        assert sorted(obj.images.ordinal(i) for i in range(COUNT)) == g["ids"]["U"]
        assert g["writes"] == v["writes"] == obj.images.header[-1]
        ms = obj.records()["ms"]
        assert len(ms) == v["n"] and np.all(ms[1:] > ms[:-1])
        times[k] = {a: (ms[ids] / 1000).tolist() for a, ids in g["ids"].items()}
    write(d / "times.json", times)
    cue = ROOT / cfg["cue"]
    old = read(cue / "specificity.json")["rows"]
    rows = []
    for r in read(ROOT / read(dense / "design.json")["labels"])["rows"]:
        if r["clock"] or not r["interval"]:
            continue
        u = r["uid"]
        k = old[u]["key"]
        lo, hi = r["interval"]
        hits = {a: int(any(lo <= t < hi for t in ts)) for a, ts in times[k].items()}
        assert hits["U"] == old[u]["available"]
        rows.append(dict(uid=u, key=k, cue=bool(old[u]["arm"]), **hits))
    assert len(rows) == 1089 and len(times) == 83
    totals = {
        s: {a: sum(r[a] for r in rows if s == "all" or r["cue"]) for a in "UABC"}
        for s in ["all", "cue"]
    }
    tests = {
        a: test([r["key"] for r in rows], [r[a] - r["U"] for r in rows]) for a in "ABC"
    }
    extra = {
        a: sum(len(set(x[a]) - set(x["U"])) for x in times.values()) for a in "ABC"
    }
    print(totals, extra, [(a, t["gain"], t["loss"], t["p"]) for a, t in tests.items()])
    write(d / "report.json", dict(totals=totals, extra=extra, tests=tests, rows=rows))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
