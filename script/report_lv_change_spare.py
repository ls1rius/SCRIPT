"""Independent auxiliary FIFO, actual witness reads, prefix and final localization checks."""

from collections import Counter, defaultdict
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_change_spare import (
    inputs,
    Spare,
    HEADER,
    reader,
    read,
    write,
    DESIGN,
)
from script.check_lv_change_dependency import (
    reconstruct,
    transitions,
    grid,
    change,
    FULL,
)
from script.report_lv_change_pairs import test, trace_pair


def audit(banks, events, v):
    by_time = defaultdict(list)
    for field, i, x, y, _ in events:
        by_time[i].append((field, x, y))
    seq = {a: reconstruct(events, a) for a in "HJ"}
    aux = {a: [] for a in "SX"}
    counts = {a: Counter() for a in "HJSX"}
    missing = {a: set() for a in counts}
    if not by_time:
        assert not v["updates"]
        return counts, missing
    active = []
    history = []
    for n in range(min(by_time), v["n"]):
        if n in by_time:
            group = by_time[n]
            cand = [max(x) for _, x, _ in group]
            primary = max(cand, key=lambda t: sum(t in x for _, x, _ in group))
            absent = [max(x) for _, x, _ in group if primary not in x]
            if absent:
                aux["S"] = (aux["S"] + absent)[-2:]
                aux["X"] = (aux["X"] + [primary] * len(absent))[-2:]
                history.append(dict(i=n, n=len(absent), **aux))
            active = (active + [n])[-5:]
            recent = [(i, f, x, y) for i in active for f, x, y in by_time[i]]
            masks = {a: {z for pair in seq[a][n] for z in pair} for a in seq}
            for a in aux:
                masks[a] = masks["J"] | set(aux[a])
        if n in by_time or change(n, FULL) is not None:
            present = {}
            for a in counts:
                keep = masks[a] | grid(n + 1)
                present[a] = {(i, f) for i, f, x, y in recent if x & keep and y & keep}
        for a, c in counts.items():
            c["checks"] += len(recent)
            c["missing"] += len(recent) - len(present[a])
            c["loss"] += len(present["H"] - present[a])
            c["gain"] += len(present[a] - present["H"])
            if len(recent) != len(present[a]):
                missing[a].update(
                    (i, f) for i, f, _, _ in recent if (i, f) not in present[a]
                )
    assert history == v["updates"]
    for a, obj in banks.items():
        assert aux[a] == obj.spare_ids()
        assert masks[a] | grid(v["n"]) == set(obj.live_slots())
    return counts, missing


def run(root):
    lazy, prior, dense, _ = inputs(root)
    sealed = read(root / "sealed.json")
    assert sealed["design"] == DESIGN and sealed["sha"] == reader.sha(
        root / "metrics.json"
    )
    assert reader.sha(prior / "report.json") == read(prior / "prefix.json")["sha"]
    previous = read(prior / "report.json")
    ref = {(r["k"], r["i"], r["field"]): r for r in previous["events"]}
    cfg = read(dense / "design.json")
    base = ROOT / cfg["source"]
    assert reader.sha(base / "routes.json") == cfg["routes_sha"]
    routes = read(base / "routes.json")
    labels = ROOT / cfg["labels"]
    assert (
        reader.sha(labels)
        == "d227ab1da88c41138ccbd75bba82d706e84bab879f145f996f51fb1a95bd068d"
    )
    iv = {
        r["uid"]: r["interval"]
        for r in read(labels)["rows"]
        if not r["clock"] and r["interval"]
    }
    counts = defaultdict(Counter)
    failed = defaultdict(list)
    rows = []
    local = []
    for k, v in read(root / "metrics.json").items():
        banks = {}
        for a in "SX":
            path = root / "states" / (k + "_" + a)
            assert reader.sha(path) == v["sha"][a]
            banks[a] = Spare.restore(path.read_bytes())
        events = sorted(transitions(banks["S"]), key=lambda e: e[1])
        checks, missing = audit(banks, events, v)
        for a, c in checks.items():
            counts[a].update(c)
            failed[a].extend((k, i, f) for i, f in sorted(missing[a]))
        for f, i, x, y, _ in events:
            r = dict(ref[k, i, f])
            for a, obj in banks.items():
                live = set(obj.live_slots())
                t = trace_pair(obj, f, i, images=True)
                r[a] = int(bool(x & live and y & live))
                for name, valid in [("old", x), ("new", y)]:
                    image = t[name]["image"]
                    assert (image["ordinal"] if image else None) == max(
                        valid & live, default=None
                    )
                    if image:
                        assert image["jpeg"][:2] == b"\xff\xd8"
                assert r[a] >= r["J"]
            rows.append(r)
        p = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(p) == routes[k]["inputs"]
        with np.load(p) as z:
            ids, text = z["uids"].tolist(), z["text"].astype(float)
        jobs = {u: dict(k=k, uid=u) for u in ids if u in iv}
        for a, obj in banks.items():
            lookup = obj.live_slots()
            slots = [obj.slot(lookup[i]) for i in sorted(lookup)]
            ts = np.array([HEADER.unpack_from(b, 4)[0] for b in slots]) / 1000
            keys = np.stack([np.frombuffer(b[-768:], np.int8) for b in slots]).astype(
                float
            )
            scores = text @ keys.T / np.linalg.norm(keys, axis=1)
            for uid, line in zip(ids, scores, strict=True):
                if uid not in iv:
                    continue
                lo, hi = iv[uid]
                good = (ts >= lo) & (ts < hi)
                jobs[uid][a] = int(good[np.argsort(-line, kind="stable")[:16]].any())
                jobs[uid][a + "_stored"] = int(good.any())
        local.extend(jobs.values())
    assert len(rows) == 6866 and len(local) == 1089
    baseline = read(prior / "prefix.json")["totals"]["J"]
    for field in ("gain", "loss", "missing"):
        assert counts["J"][field] == baseline[field]
    assert counts["J"]["checks"] == baseline["evaluated"]
    groups = {g: Counter() for g in ("all", "early", "middle", "recent")}
    for r in rows:
        for group in (
            "all",
            "recent" if r["rank"] <= 5 else "middle" if r["rank"] <= 10 else "early",
        ):
            for a in "HJSX":
                groups[group][a] += r[a]
    tests = {
        a: test([r["k"] for r in rows], [r["S"] - r[a] for r in rows]) for a in "XJ"
    }
    loc = {a: sum(r[a] for r in local) for a in ["S", "X", "S_stored", "X_stored"]}
    passed = (
        not counts["S"]["loss"]
        and not counts["S"]["missing"]
        and tests["X"]["p"] < 0.05
        and tests["X"]["ci"][0] > 0
    )
    print(groups, loc, dict(counts), tests, passed)
    write(
        root / "report.json",
        dict(
            design=DESIGN,
            seal=reader.sha(root / "sealed.json"),
            groups=groups,
            counts=counts,
            unique_missing=failed,
            loc=loc,
            tests=tests,
            passed=passed,
            rows=rows,
            local=local,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
