"""Independently check both chronological gaps and decode each new view."""

from pathlib import Path
from collections import Counter
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_interval_fixed import inputs, packets, frame, reader, read, write, np


def run(root):
    src = ROOT / read(root / "design.json")["source"]
    prev = read(src / "7b/candidates.json")
    d = root / "7b"
    reader.clean.verify(d)
    jobs, banks, c, ref = inputs(root)
    assert (
        jobs == read(d / "queries.json")
        and c == read(d / "candidates.json")
        and ref == read(d / "reference.json")
    )
    labels = {
        r["uid"]: r["interval"]
        for r in read(
            ROOT / "workdirs/online-cell-capacity-20261213-r1/locations.json"
        )["rows"]
    }
    stable = set(read(src / "positions.json")["groups"]["stable"])
    assert {u for u, v in c.items() if v and not v["changed"]} == stable
    times = {}
    for u, x in c.items():
        v = prev[u]
        key = v["bank"]
        if key not in times:
            s = v["aliases"]["H"][0]
            assert s != "new"
            times[key] = packets(ROOT / s / "banks" / key)[1]
        h, r, m = [v["views"][a] for a in "HRM"]
        (target,) = set(r) - set(m)
        (old,) = set(m) - set(r)
        lo, hi = labels[u]
        assert lo <= target < hi
        lower, upper = -np.inf, np.inf
        for seq in (h, r):
            j = seq.index(target)
            if j:
                lower = max(lower, seq[j - 1])
            if j < 15:
                upper = min(upper, seq[j + 1])
        opts = [t for t in times[key] if lower < t < upper and not lo <= t < hi]
        if not x:
            assert not opts
            continue
        assert x["options"] == len(opts)
        assert x["control"] == (
            old if old in opts else min(opts, key=lambda t: (abs(t - target), t))
        )
        for a, b in ("HD", "RM"):
            diff = [
                (s, t)
                for s, t in zip(x["views"][a], x["views"][b], strict=True)
                if s != t
            ]
            assert diff == [(target, x["control"])]
            assert x["views"][a] == v["views"][a]
    new = 0
    for k, qs in jobs.items():
        assert (d / "banks" / k).resolve() == banks[k].resolve()
        n, ts, images = packets(d / "banks" / k)
        bank = dict(zip(ts, images, strict=True))
        assert len(bank) == n
        for u, q in qs.items():
            for a, seq in q["views"].items():
                if u != "anchor":
                    assert c[u]["aliases"][a] == ["new", a]
                    new += 1
                assert len(seq) == 16 and sorted(set(seq)) == seq
                assert all(frame(bank[t]).size == (336, 196) for t in seq)
    feasible = [x for x in c.values() if x]
    change = [x for x in feasible if x["changed"]]
    assert len(feasible) >= 100 and len(change) >= 50
    result = dict(
        feasible=len(feasible),
        changed=len(change),
        missing=len(c) - len(feasible),
        different=sum(x["views"]["H"] != x["views"]["R"] for x in feasible),
        new=new,
        by_store=Counter(x["store"] for x in feasible),
        median_gap=float(np.median([x["distance"] for x in change])),
        old_median_gap=float(np.median([abs(x["target"] - x["old"]) for x in change])),
        reused=4 * len(feasible) - new,
    )
    print(result)
    write(root / "audit.json", result)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
