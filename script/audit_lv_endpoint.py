"""Exact conditional localization null for endpoint replacement."""

import sys, math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand import sources, read, write, reader
from script.run_lv_expand_qa import packets


def allocations(delta, a, b):
    ways = Counter({(0, 0, 0): 1})
    for first, last in delta:
        new = ways.copy()
        for (i, j, x), n in ways.items():
            if i < a:
                new[i + 1, j, x + first] += n
            if j < b:
                new[i, j + 1, x + last] += n
        ways = new
    out = Counter({x: n for (i, j, x), n in ways.items() if (i, j) == (a, b)})
    assert sum(out.values()) == math.comb(len(delta), a) * math.comb(len(delta) - a, b)
    return out


def run(d):
    read_choices = read(d / "choices.json")
    src = ROOT / read(d / "design.json")["source"]
    _, _, dense = sources(src)
    cfg = read(dense / "design.json")
    queries = read(ROOT / cfg["source"] / "gpu/queries.json")
    jobs = read(d / "endpoint_inputs.json")
    scores = read(d / "endpoint_hits.json")
    orig = read(src / "assignments.json")
    entries = {}
    for k, v in read(src / "sealed.json")["results"].items():
        path = src / "states" / k
        assert reader.sha(path) == v["sha"]
        _, ts, _ = packets(path)
        assert len(set(ts)) == 169
        entries[k] = sorted(ts)
    groups = defaultdict(list)
    details = {}
    for r in read(ROOT / cfg["labels"])["rows"]:
        if r["clock"] or not r["interval"]:
            continue
        u = r["uid"]
        k = orig[u]["key"]
        ts = entries[k]
        base = orig[u]["times"]["E"]
        assert len(set(base)) == 16 and set(base) <= set(ts)
        lo, hi = r["interval"]

        def hit(seq):
            return int(any(lo <= t < hi for t in seq))

        def change(t):
            return base if t in base else base[:15] + [t]

        views = [base, change(ts[0]), change(ts[-1])]
        arm = 0
        if u in jobs:
            arm = read_choices[u]["absolute"]
            assert arm in (1, 2) and jobs[u]["prompt"].startswith(queries[k][u])
            assert jobs[u]["views"]["Z"] == sorted(views[arm])
            assert scores[u] == dict(E=hit(base), Z=hit(views[arm]))
        y = [hit(x) for x in views]
        groups[k].append((arm, y[1] - y[0], y[2] - y[0]))
        details[u] = dict(
            key=k,
            arm=arm,
            base=y[0],
            first=y[1],
            last=y[2],
            actual=y[arm],
            best=max(y),
            available=hit(ts),
        )
    assert len(details) == 1089 and set(scores) == set(jobs) <= set(details)
    dist = Counter({0: 1})
    for g in groups.values():
        c = Counter(r[0] for r in g)
        w = allocations([x[1:] for x in g], c[1], c[2])
        new = Counter()
        for i, n in w.items():
            for j, m in dist.items():
                new[i + j] += n * m
        dist = new

    def summarize(g):
        return {
            a: sum(r[a] for r in g)
            for a in ["base", "first", "last", "actual", "best", "available"]
        }

    summary = {
        s: summarize(g)
        for s, g in [
            ("all", list(details.values())),
            ("cued", [r for r in details.values() if r["arm"]]),
        ]
    }
    net = summary["all"]["actual"] - summary["all"]["base"]
    n = sum(dist.values())
    test = dict(
        net=net,
        n=n,
        expected=sum(x * y for x, y in dist.items()) / n,
        p=sum(y for x, y in dist.items() if x >= net) / n,
        distribution=dict(sorted(dist.items())),
    )
    print(summary, test)
    write(d / "specificity.json", dict(summary=summary, test=test, rows=details))


if __name__ == "__main__":
    d = Path(sys.argv[1])
    run(d)
