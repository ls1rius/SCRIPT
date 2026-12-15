"""Where did interval support disappear? Discrete stabbing with a disjoint lower certificate."""

import sys, bisect
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand import sources, read, write, reader, Expanded, COUNT
from script_core.lv_mixed import change


def stab(intervals):
    chosen = []
    witnesses = []
    for lo, hi, u in sorted(intervals, key=lambda x: x[1]):
        if not chosen or lo > chosen[-1]:
            chosen.append(hi)
            witnesses.append([lo, hi, u])
    assert all(x[1] < y[0] for x, y in zip(witnesses, witnesses[1:]))
    assert all(any(lo <= i <= hi for i in chosen) for lo, hi, _ in intervals)
    return chosen, witnesses


def run(d):
    cfg = read(d / "design.json")
    src = ROOT / cfg["source"]
    _, _, dense = sources(src)
    labels = read(ROOT / read(dense / "design.json")["labels"])["rows"]
    old = read(ROOT / cfg["cue"] / "specificity.json")["rows"]
    states = read(src / "sealed.json")["results"]
    admit = [
        i
        for i in range(max(v["n"] for v in states.values()))
        if change(i, COUNT) is not None
    ]
    groups = defaultdict(list)
    for r in labels:
        if r["uid"] in old:
            groups[old[r["uid"]]["key"]].append(r)
    cover = {}
    rows = {}
    for k, g in groups.items():
        f = src / "states" / k
        assert reader.sha(f) == states[k]["sha"]
        obj = Expanded.restore(f.read_bytes())
        ts = (obj.records()["ms"] / 1000).tolist()
        ids = admit[: bisect.bisect_left(admit, len(ts))]
        assert len(ids) == states[k]["writes"]
        times = [ts[i] for i in ids]
        intervals = []
        for r in g:
            u = r["uid"]
            lo, hi = r["interval"]
            s = old[u]
            l, h = [bisect.bisect_left(times, t) for t in (lo, hi)]
            if l < h:
                intervals.append((l, h - 1, u))
            seq = [
                int(bisect.bisect_left(ts, lo) < bisect.bisect_left(ts, hi)),
                int(l < h),
                s["available"],
                s["base"],
                s["actual"],
            ]
            assert seq[0] >= seq[1] >= seq[2] >= max(seq[3:])
            rows[u] = dict(key=k, arm=s["arm"], stages=seq, seconds=hi - lo)
        indices, witnesses = stab(intervals)
        assert len(indices) < COUNT
        cover[k] = dict(ordinals=[ids[i] for i in indices], witnesses=witnesses)
    assert len(rows) == len(old) == 1089
    totals = {
        a: list(
            map(
                sum,
                zip(*(x["stages"] for x in rows.values() if a == "all" or x["arm"])),
            )
        )
        for a in ["all", "cue"]
    }
    maximum = max(len(v["ordinals"]) for v in cover.values())
    print(totals, maximum, Counter(sum(v["stages"]) for v in rows.values()))
    write(
        d / "bound.json",
        dict(totals=totals, maximum=maximum, by_video=cover, rows=rows),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
