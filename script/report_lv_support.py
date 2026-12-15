"""Check if peer scores indicate evidence marginally and within matched ranks."""

from pathlib import Path
from collections import Counter, defaultdict
import sys, time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_residual import (
    batches,
    source,
    read,
    write,
    reader,
    COUNT,
    ROOM,
    groups,
    residual,
    choose,
)
from script.report_lv_gap import compare
from script.audit_lv_answers import verify

DESIGN = "ad1d94773126dac57e1172566f6387075638548fdc3d210d8ba57f9cc1e62951"


def reorder(v, similar, r):
    fixed = r[:8].tolist()
    p = np.argsort(-v[r], kind="stable")
    order = list(dict.fromkeys(fixed + r[p].tolist()))
    return choose(order, similar=similar)


def crosscheck(v, similar, r):
    fixed = r[:8].tolist()
    selected = fixed.copy()
    block = similar[selected].any(axis=0)
    priority = r[np.argsort(-v[r], kind="stable")]
    while len(selected) < 16 and not block.all():
        selected.append(priority[~block[priority]][0])
        block |= similar[selected[-1]]
    return list(dict.fromkeys(selected + priority.tolist()))[:16]


def retrieve(s, q):
    ids = sorted(range(COUNT), key=s.ordinal)
    stamps = [s.ordinal(i) for i in ids]
    tags = groups(s, stamps)
    times = np.array([s.at(i)[0] for i in stamps]) / 1000
    x = np.array(
        [np.frombuffer(s.slot(i), np.int8, offset=4 + ROOM) for i in ids], np.float32
    )
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    sim = x @ x.T
    adjacent = sim >= 0.90
    vals = (q @ x.T).astype(float)
    offsets = {}
    for a, g in tags.items():
        offsets[a] = vals - residual(vals, g)
        members = defaultdict(list)
        for j, c in enumerate(g):
            members[c].append(j)
        direct = np.zeros_like(vals)
        for idx in members.values():
            centered = vals[:, idx] - vals.mean(1, keepdims=True)
            direct[:, idx] = (centered.sum(1, keepdims=True) - centered) / (
                3 + len(idx)
            )
        np.testing.assert_allclose(offsets[a], direct, atol=1e-13)
    result = []
    for i, v in enumerate(vals):
        rank = np.argsort(-v, kind="stable")
        scores = {a: v + d[i] for a, d in offsets.items()}
        scores.update(U=offsets["H"][i], Z=offsets["X"][i], M=v - offsets["H"][i], V=v)
        selected = {}
        for a, t in scores.items():
            slots = reorder(t, sim, rank)
            assert slots == crosscheck(t, adjacent, rank)
            assert len(set(slots)) == 16 and slots[:8] == rank[:8].tolist()
            selected[a] = times[slots].tolist()
        result.append((rank, selected, {a: d[i] for a, d in offsets.items()}))
    return times, result


def auc(t, valid, rank, offsets):
    pos, neg = np.where(valid)[0], np.where(~valid)[0]
    if not len(pos) or not len(neg):
        return {}
    i, j = np.repeat(pos, len(neg)), np.tile(neg, len(pos))
    pair = np.argsort(rank) // 2
    out = {}
    for name, mask in [
        ("global", np.ones(len(i), bool)),
        ("near", abs(t[i] - t[j]) <= 30),
        ("adjacent", pair[i] == pair[j]),
    ]:
        if not mask.any():
            continue
        out[name] = {}
        for a, v in offsets.items():
            d = v[i[mask]] - v[j[mask]]
            out[name][a] = float(
                0.5 + 0.5 * np.where(abs(d) < 1e-12, 0, np.sign(d)).mean()
            )
    return out


def bootstrap(rows, name):
    part = [r for r in rows if name in r["auc"]]
    keys, ids = np.unique([r["key"] for r in part], return_inverse=True)
    n = np.bincount(ids)
    idx = np.random.default_rng(1213).integers(len(n), size=(10000, len(n)))
    data = np.array([[r["auc"][name][a] for a in "HXAP"] for r in part])
    d = dict(n=len(part), videos=len(n))
    for a, v in zip(["H", "X", "A", "P", "H-X"], [*data.T, data[:, 0] - data[:, 1]]):
        boot = np.bincount(ids, weights=v)[idx].sum(1) / n[idx].sum(1)
        d[a] = dict(mean=float(v.mean()), ci=np.percentile(boot, [2.5, 97.5]).tolist())
    return d


def stats(rows):
    keys = [r["key"] for r in rows]
    totals = {k: sum(r["hits"][k] for r in rows) for k in rows[0]["hits"]}
    tests = {}
    for a, b in ["HV", "HX", "HM", "AV", "PV", "UZ", "UV"]:
        diff = np.array([r["hits"][a] - r["hits"][b] for r in rows])
        test = compare(keys, diff)
        verify(keys, diff, 1, test)
        tests[a + b] = test
    return dict(n=len(rows), totals=totals, tests=tests)


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    prior = ROOT / cfg["source"]
    assert reader.sha(prior / "report.json") == cfg["sha"]
    assert reader.sha(prior / "choices.json") == read(prior / "report.json")["choices"]
    _, _, spec, _ = source(prior)
    old = read(prior / "choices.json")["jobs"]
    selected = {}
    cpu = 0
    for k, s, ids, q in batches(prior):
        t0 = time.process_time()
        times, choices = retrieve(s, q)
        cpu += time.process_time() - t0
        for uid, (rank, c, offsets) in zip(ids, choices, strict=True):
            ref = old[uid]
            assert (
                k == ref["key"]
                and ref["times"]["H"] == c["M"]
                and ref["times"]["V"] == c["V"]
            )
            selected[uid] = (times, rank, c, offsets)
    rows = []
    for item in read(ROOT / spec["labels"])["rows"]:
        if item["clock"] or item["interval"] is None:
            continue
        u = item["uid"]
        t, rank, c, offsets = selected[u]
        lo, hi = item["interval"]
        hits = {a: int(any(lo <= j < hi for j in v)) for a, v in c.items()}
        rows.append(
            dict(
                uid=u,
                key=old[u]["key"],
                duration=hi - lo,
                hits=hits,
                times=c,
                auc=auc(t, (t >= lo) & (t < hi), rank, offsets),
            )
        )
    assert len(set(r["uid"] for r in rows)) == len(rows) == 1089
    full = stats(rows)
    short = stats([r for r in rows if r["duration"] <= 8])
    mechanism = {k: bootstrap(rows, k) for k in ["global", "near", "adjacent"]}
    passed = all(
        full["tests"][k]["ci"][0] > 0 and full["tests"][k]["p"] < 0.05
        for k in ["HV", "HX"]
    )
    write(
        root / "report.json",
        dict(
            design=DESIGN,
            complete=True,
            passed=passed,
            cpu_with_checks=cpu,
            all=full,
            short=short,
            mechanism=mechanism,
            rows=rows,
        ),
    )
    print(passed, cpu, full["totals"], short["totals"])
    for k, t in full["tests"].items():
        print(k, t["net"], t["p"])
    for k, v in mechanism.items():
        print(k, v["n"], v["H"], v["X"], v["H-X"])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
