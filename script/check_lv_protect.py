"""Rebuild VU from integer nibbles, enumerate quota and exchange controls."""

import sys, itertools
from pathlib import Path
from collections import Counter
from fractions import Fraction
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_lv_protect import (
    reader,
    read,
    write,
    sources,
    source,
    Wide,
    HEADER,
    DESIGN,
)


def expected(fixed, pool, n, good, other=(), m=0):
    a = list(itertools.combinations(pool, n))
    b = list(itertools.combinations(other, m))
    return Fraction(
        sum(bool(good.intersection(fixed + x + y)) for x in a for y in b),
        len(a) * len(b),
    )


def rebuild(h, add, same):
    n = 16 - len(add)
    locked = h[: min(8, n)] + add
    order = list(locked)
    for j in h[8:]:
        if not same[j, order].any():
            order.append(j)
    return (order + [j for j in h if j not in order])[:16]


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    assert reader.sha(root / "report.json") == read(root / "audit-design.json")["sha"]
    hh = ROOT / read(root / "design.json")["source"]
    _, bits, rs = sources(hh)
    _, _, spec, _ = source(rs)
    labels = {r["uid"]: r["interval"] for r in read(ROOT / spec["labels"])["rows"]}
    base = {r["uid"]: r["times"]["H"] for r in read(bits / "report.json")["rows"]}
    wide = {r["uid"]: r["times"] for r in read(hh / "report.json")["rows"]}
    refs = read(root / "report.json")["rows"]
    results = []
    tally = Counter()
    for key, v in read(hh / "metrics.json").items():
        path = hh / "states" / key
        assert reader.sha(path) == v["sha"]
        bank = Wide.restore(path.read_bytes())
        data = sorted(
            (HEADER.unpack_from(bank.slot(i), 4)[0] / 1000, bytes(bank.slot(i)[-384:]))
            for i in range(460)
        )
        times = [t for t, _ in data]
        ix = {t: i for i, t in enumerate(times)}
        raw = np.frombuffer(b"".join(b for _, b in data), np.uint8)
        x = np.column_stack([raw & 15, raw >> 4]).reshape(460, 768).astype(np.int64) - 7
        dot = x @ x.T
        d = dot.diagonal()
        same = (dot > 0) & (100 * dot**2 >= 81 * d[:, None] * d[None, :])
        shifted = np.roll(same, (230, 230), (0, 1))
        for r in refs:
            if r["key"] != key:
                continue
            u = r["uid"]
            h = [ix[t] for t in base[u]]
            w = [ix[t] for t in wide[u]]
            add = [j for j in w if j not in h]
            n = 16 - len(add)
            assert [j for j in w if j in h] == h[:n]
            lo, hi = labels[u]
            good = {j for j, t in enumerate(times) if lo <= t < hi}
            vu = rebuild(h, add, same)
            vx = rebuild(h, add, shifted)
            for a, j in dict(
                VU=vu,
                V=rebuild(h, add[:2], same),
                C=h[: 16 - min(2, len(add))] + add[:2],
                W=w,
                H=h,
            ).items():
                assert set(r["times"][a]) == {times[i] for i in j}
                assert r["hits"][a] == int(bool(good.intersection(j)))
            assert (
                expected(tuple(h[:8] + add[:2]), h[8:], 8 - min(2, len(add)), good) * 56
                == r["hits"]["R"]
            )
            cut = min(8, n)
            fixed = tuple(h[:cut] + add)
            k = len(set(vu) - set(w))
            tally[k] += 1
            random = expected(fixed, h[cut:], n - cut, good)
            match = expected(fixed, h[cut:n], n - cut - k, good, h[n:], k)
            results.append(
                dict(
                    key=key,
                    uid=u,
                    W=r["hits"]["W"],
                    VU=r["hits"]["VU"],
                    shift=int(bool(good.intersection(vx))),
                    random=float(random),
                    match=float(match),
                    changed=k,
                )
            )
    assert len(results) == 1089
    keys, idx = np.unique([r["key"] for r in results], return_inverse=True)
    draws = np.random.default_rng(1213).integers(len(keys), size=(10000, len(keys)))
    counts = np.bincount(idx)[draws].sum(1)
    tests = {}
    for a in ("W", "shift", "random", "match"):
        diff = np.bincount(idx, weights=[r["VU"] - r[a] for r in results])
        boot = 100 * diff[draws].sum(1) / counts
        tests[a] = dict(
            total=sum(r[a] for r in results),
            delta=float(diff.sum()),
            ci=np.percentile(boot, [2.5, 97.5]).tolist(),
        )
    print(tally, tests)
    write(
        root / "checked.json",
        dict(
            sha=reader.sha(root / "report.json"),
            changes=dict(tally),
            tests=tests,
            rows=results,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
