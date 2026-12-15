"""Protect a subset of prior evidence when admitting newly available images."""

from pathlib import Path
import sys, time
from math import comb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_lv_h460 import (
    read,
    write,
    reader,
    sources,
    source,
    Wide,
    spread,
    decode,
    rotate,
    compare,
    verify,
    HEADER,
)

DESIGN = "03efed366c5e4cb011ce056bdb987dc764bbf37fa19f24e94a862573b56e3713"


def protect(h, new, groups=None, sim=None):
    keep = h[: min(8, 16 - len(new))] + new
    skip = []
    for j in h[8:]:
        if len(keep) == 16:
            break
        if any(
            (groups[j] == groups[k] if groups is not None else sim[j, k] >= 0.9)
            for k in keep
        ):
            skip.append(j)
        else:
            keep.append(j)
    return keep + skip[: 16 - len(keep)]


def choose(order, old, groups, sim):
    h = [j for j in order if old[j]][:16]
    new = [j for j in order[:16] if not old[j]]
    c = new[:2]
    out = dict(
        H=h,
        W=order[:16],
        C=h[: 16 - len(c)] + c,
        S=protect(h, c, groups),
        X=protect(h, c, groups[230:] + groups[:230]),
        V=protect(h, c, sim=sim),
        SU=protect(h, new, groups),
        VU=protect(h, new, sim=sim),
    )
    for a, seq in out.items():
        assert len(set(seq)) == len(seq) == 16
        if a != "H":
            assert set(seq) - set(h) == set(new if a in ("W", "SU", "VU") else c)
    return out, c


def random56(inside, h, c):
    if inside[h[:8] + c].any():
        return 56
    m = int(inside[h[8:]].sum())
    d = comb(8, len(c))
    assert 56 % d == 0
    return 56 - comb(8 - m, 8 - len(c)) * (56 // d)


def select(bank, q):
    slots = sorted(range(460), key=bank.ordinal)
    index = [bank.ordinal(j) for j in slots]
    records = [bank.at(j) for j in index]
    times = np.array([r[0] / 1000 for r in records])
    groups = [
        (1, *r[6:11]) if np.count_nonzero(r[6:11]) >= 3 else (0, *r[1:6])
        for r in records
    ]
    old = np.isin(index, spread(bank.header[2], 384))
    x = decode(b"".join(bank.slot(j)[-384:] for j in slots), "H")
    sim = x @ x.T
    orders = np.argsort(-(rotate(q) @ x.T), kind="stable")
    return times, [choose(order, old, groups, sim) for order in orders.tolist()]


def summary(rows):
    keys = [r["key"] for r in rows]
    hits = {a: np.array([r["hits"][a] for r in rows]) for a in rows[0]["hits"]}
    w, h = hits["W"], hits["H"]
    tests = {}
    for a, b in [
        ("C", "W"),
        ("C", "R"),
        ("S", "X"),
        ("S", "C"),
        ("V", "C"),
        ("SU", "W"),
        ("VU", "W"),
    ]:
        scale = 56 if b == "R" else 1
        d = hits[a] * scale - hits[b]
        result = compare(keys, d)
        for k in ("net", "gain", "loss", "pp", "equal_video_pp"):
            result[k] /= scale
        for k in ("ci", "equal_ci", "leave_one_range"):
            result[k] = [x / scale for x in result[k]]
        verify(keys, d, scale, result)
        tests[a + "-" + b] = result
    details = {}
    for a, x in hits.items():
        y = x / (56 if a == "R" else 1)
        details[a] = dict(
            total=float(y.sum()),
            rescued=float((y * h * (1 - w)).sum()),
            sacrificed=float(((1 - y) * w * (1 - h)).sum()),
            both_lost=float(((1 - y) * w * h).sum()),
        )
    return dict(n=len(rows), details=details, union=int((h | w).sum()), tests=tests)


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    hh = ROOT / cfg["source"]
    assert (
        reader.sha(hh / "report.json")
        == cfg["sha"]
        == read(hh / "checked.json")["report"]
    )
    assert reader.sha(hh / "sealed.json") == read(hh / "report.json")["sealed"]
    assert reader.sha(hh / "metrics.json") == read(hh / "sealed.json")["metrics"]
    _, _, rs = sources(hh)
    _, _, spec, src = source(rs)
    refs = {r["uid"]: r for r in read(hh / "report.json")["rows"]}
    routes = read(src / "routes.json")
    labels = {r["uid"]: r["interval"] for r in read(ROOT / spec["labels"])["rows"]}
    rows = []
    cpu = 0
    for k, v in read(hh / "metrics.json").items():
        path = hh / "states" / k
        vec = src / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(path) == v["sha"] and reader.sha(vec) == routes[k]["inputs"]
        bank = Wide.restore(path.read_bytes())
        assert bank.info[0]
        with np.load(vec) as z:
            ids, q = z["uids"].tolist(), z["text"]
        t = time.process_time()
        times, choices = select(bank, q)
        cpu += time.process_time() - t
        for uid, (seq, c) in zip(ids, choices, strict=True):
            if uid not in refs:
                continue
            r = refs[uid]
            assert k == r["key"] and times[seq["W"]].tolist() == r["times"]
            lo, hi = labels[uid]
            inside = (lo <= times) & (times < hi)
            hits = {a: int(inside[j].any()) for a, j in seq.items()}
            for a in "HW":
                assert hits[a] == r["hits"][a]
            hits["R"] = random56(inside, seq["H"], c)
            rows.append(
                dict(
                    key=k,
                    uid=uid,
                    duration=hi - lo,
                    hits=hits,
                    times={a: times[j].tolist() for a, j in seq.items()},
                )
            )
    assert len(rows) == len(set(r["uid"] for r in rows)) == 1089
    stats = summary(rows)
    short = summary([r for r in rows if r["duration"] <= 8])
    passed = all(stats["tests"][k]["ci"][0] > 0 for k in ("C-W", "C-R"))
    write(
        root / "report.json",
        dict(
            complete=True,
            design=DESIGN,
            passed=passed,
            cpu=cpu,
            stats=stats,
            short=short,
            rows=rows,
            random_units=56,
        ),
    )
    print(cpu, stats["details"], short["details"])
    for k, v in stats["tests"].items():
        print(k, v["ci"], v["p"])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
