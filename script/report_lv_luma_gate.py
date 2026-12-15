"""Evaluate single-request transfer against run validity and annotated intervals."""

from pathlib import Path
import sys, time, math
from collections import Counter
from multiprocessing import Pool
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_luma_gate import (
    sources,
    read,
    write,
    reader,
    Gate,
    HEADER,
    Y,
    DESIGN,
)
from script.report_mid_ties import exact_flip

ARMS = "UGAIJ"


def flip(z):
    # Polynomial coefficients packed into base 2^(n+1) digits without carry.
    z = list(map(int, z))
    obs = abs(sum(z))
    if not obs:
        return 1.0
    top = (sum(map(abs, z)) - obs) // 2
    width = (len(z) + 8) // 8
    lim = (1 << (8 * width * (top + 1))) - 1
    p = 1
    for x in z:
        if abs(x) <= top:
            p = (p + (p << (abs(x) * width * 8))) & lim
    return 2 * (p % ((1 << (8 * width)) - 1)) / (2 ** len(z))


def check(job):
    root, k, v, labels = job
    path = root / "states" / k
    assert reader.sha(path) == v["sha"]
    s = Gate.restore(path.read_bytes())
    n = v["n"]
    assert s.core.info == (True, v["writes"]) and s.core.header[2] == n
    events = s.core.records()
    ms = events["ms"].astype(np.int64)
    raw = events["raw"][:, 3]
    versions = np.cumsum(np.r_[True, raw[:-1] != raw[1:]])
    jump = np.array([s.delta(i) for i in range(n)])
    big = np.cumsum(jump >= 24 * Y)
    distance = np.cumsum(jump)
    image = {}
    for j in range(384):
        b = s.core.slot(j)[4:]
        stamp, length = HEADER.unpack_from(b)
        idx = s.core.ordinal(j)
        assert ms[idx] == stamp
        image[idx] = bytes(b[8 : 8 + length])
    last = np.full(n, -1)
    last[list(image)] = list(image)
    prev = np.maximum.accumulate(last)
    good = versions == versions[prev]
    base = (prev >= 0) & (big == big[prev])
    masks = dict(
        U=prev >= 0,
        G=base,
        A=base & (ms - ms[prev] <= 1000),
        J=base & (np.arange(n) - prev <= 1),
        I=base & (distance - distance[prev] < 24 * Y),
    )
    cpu = {}
    for p, mask in masks.items():
        t = time.process_time()
        for i, j in enumerate(np.where(mask, prev, -1).tolist()):
            actual, b = s.query(i, p)
            assert actual == (None if j < 0 else j) and b == image.get(j)
        cpu[p] = time.process_time() - t
    scores = {}
    for name, subset in [("all", np.ones(n, bool)), ("nonzero", raw != 0)]:
        scores[name] = {}
        for p, mask in masks.items():
            valid = mask & subset
            scores[name][p] = [
                int((valid & good).sum()),
                int((valid & ~good).sum()),
                int((subset & ~mask).sum()),
            ]
    windows = []
    for r in labels:
        lo, hi = r["interval"]
        i = int(np.searchsorted(ms / 1000, hi) - 1)
        assert i >= 0
        windows.append(
            dict(
                uid=r["uid"],
                eligible=bool(ms[i] / 1000 >= lo),
                duration=hi - lo,
                credit={
                    p: (1 if lo <= ms[prev[i]] / 1000 < hi else -1) if mask[i] else 0
                    for p, mask in masks.items()
                },
            )
        )
    return k, dict(
        cpu=cpu,
        scores=scores,
        windows=windows,
        n=n,
        direct=int((last >= 0).sum()),
        breaks=int(big[-1]),
        max_gap=int(np.diff(sorted(image)).max()),
    )


def compare(x, y, penalty):
    coef = np.array([2, -int(2 * penalty), 0])
    z = (x - y) @ coef
    counts = x.sum(1)
    assert np.array_equal(counts, y.sum(1))
    draw = np.random.default_rng(1213).integers(len(z), size=(10000, len(z)))
    boot = 50 * z[draw].sum(1) / counts[draw].sum(1)
    p = flip(z)
    if sum(abs(z)) < 4000:
        assert abs(p - exact_flip(z.tolist())) < 1e-12
    return dict(
        p=p,
        net=float(z.sum() / 2),
        pp=float(50 * z.sum() / counts.sum()),
        ci=np.percentile(boot, [2.5, 97.5]).tolist(),
    )


def run(root):
    _, _, _, spec = sources(root)
    seal = read(root / "sealed.json")
    assert seal["design"] == DESIGN and reader.sha(root / "metrics.json") == seal["sha"]
    labels = [
        r
        for r in read(ROOT / spec["labels"])["rows"]
        if not r["clock"] and r["interval"] is not None
    ]
    jobs = [
        (root, k, v, [r for r in labels if r["key"] == k])
        for k, v in sorted(read(root / "metrics.json").items())
    ]
    with Pool(6) as pool:
        rows = dict(pool.map(check, jobs))
    assert len(rows) == 83 and sum(len(r["windows"]) for r in rows.values()) == 1089
    stats = {}
    for name in ["all", "nonzero", "windows", "short"]:
        data = {}
        for a in ARMS:
            if name in ("all", "nonzero"):
                x = [r["scores"][name][a] for r in rows.values()]
            else:
                x = []
                for r in rows.values():
                    c = Counter(
                        w["credit"][a]
                        for w in r["windows"]
                        if name == "windows" or w["duration"] <= 8
                    )
                    x.append([c[1], c[-1], c[0]])
            data[a] = np.array(x)
        stats[name] = dict(
            totals={a: x.sum(0).tolist() for a, x in data.items()},
            tests={
                str(p) + a: compare(data["I"], data[a], p)
                for p in [1, 0.5, 2]
                for a in "GAJ"
            },
        )
        print(
            name,
            stats[name]["totals"],
            stats[name]["tests"]["1G"],
            stats[name]["tests"]["1A"],
        )
    assert sum(stats["all"]["totals"]["U"]) == 340416
    passed = all(
        t["ci"][0] > 0 and t["p"] < 0.05
        for name, t in stats["all"]["tests"].items()
        if name in ["1G", "1A"]
    )
    cpu = {a: sum(r["cpu"][a] for r in rows.values()) for a in ARMS}
    write(
        root / "report.json",
        dict(
            complete=True,
            design=DESIGN,
            sealed=reader.sha(root / "sealed.json"),
            passed=passed,
            cpu=cpu,
            stats=stats,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
