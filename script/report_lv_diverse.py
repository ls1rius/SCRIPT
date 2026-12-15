"""Query-time redundancy controls using only a sealed Mini state and text keys."""

import sys, time
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_mini import reader, read, write, Mini, inputs, COUNT, ROOM, HEADER
from script.report_mid_ties import inference

DESIGN = "5528094718bfa9f7e09d7ef7f0964da356339cc03ee5c30d0425c91e63ed6813"


def choose(order, groups=None, similar=None):
    keep = list(order[:8])
    rejected = []
    seen = set(groups[j] for j in keep) if groups is not None else set()
    for j in order[8:]:
        redundant = (
            groups[j] in seen
            if groups is not None
            else any(similar[j, k] >= 0.90 for k in keep)
        )
        if redundant:
            rejected.append(j)
            continue
        if groups is not None:
            seen.add(groups[j])
        keep.append(j)
        if len(keep) == 16:
            break
    return keep + rejected[: 16 - len(keep)]


def select(obj, text):
    indices = sorted(range(COUNT), key=obj.ordinal)
    slots = [obj.slot(j)[4:] for j in indices]
    records = [obj.at(obj.ordinal(j)) for j in indices]
    times = np.array([HEADER.unpack_from(b)[0] for b in slots]) / 1000
    x = np.stack([np.frombuffer(b, np.int8, offset=ROOM) for b in slots]).astype(
        np.float32
    )
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    rank = np.argsort(-(text @ x.T), kind="stable")
    raw = [r[1:6] for r in records]
    state = [
        (1, *r[6:11]) if np.count_nonzero(r[6:11]) >= 3 else (0, *r[1:6])
        for r in records
    ]
    p = [k for k, n in Counter(state).items() for _ in range(n)]
    groups = dict(
        S=state, X=state[192:] + state[:192], P=p, T=list(np.arange(COUNT) // 4), R=raw
    )
    assert Counter(p) == Counter(state) == Counter(groups["X"])
    sim = x @ x.T
    choices = []
    for order in rank.tolist():
        item = {a: choose(order, g) for a, g in groups.items()}
        item.update(D=order[:16], V=choose(order, similar=sim))
        assert all(len(set(j)) == 16 and j[:8] == order[:8] for j in item.values())
        choices.append({a: times[j].tolist() for a, j in item.items()})
    return choices, dict(unique=len(set(state)), fallback=sum(k[0] == 0 for k in state))


def main(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    mini = ROOT / cfg["mini"]
    assert reader.sha(mini / "report.json") == cfg["sha"]
    _, dense, _ = inputs(mini)
    spec = read(dense / "design.json")
    src = ROOT / spec["source"]
    assert reader.sha(src / "routes.json") == spec["routes_sha"]
    routes = read(src / "routes.json")
    jobs = {}
    counts = {}
    cpu = 0
    for k, v in read(mini / "metrics.json").items():
        p = mini / "states" / k
        assert reader.sha(p) == v["sha"]
        obj = Mini.restore(p.read_bytes())
        assert obj.info[0]
        path = src / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(path) == routes[k]["inputs"]
        with np.load(path) as z:
            ids, text = z["uids"].tolist(), z["text"]
        t = time.process_time()
        choices, counts[k] = select(obj, text)
        cpu += time.process_time() - t
        for uid, choice in zip(ids, choices, strict=True):
            jobs[uid] = (k, choice)
    refs = read(mini / "report.json")["rows"]
    labels = {r["uid"]: r["interval"] for r in read(ROOT / spec["labels"])["rows"]}
    rows = []
    for r in refs:
        u = r["uid"]
        k, times = jobs[u]
        assert k == r["key"] and times["D"] == r["times"]["D"]
        lo, hi = labels[u]
        hit = lambda seq: int(any(lo <= t < hi for t in seq))
        rows.append(
            dict(
                uid=u,
                key=k,
                times=times,
                duration=hi - lo,
                base=hit(times["D"][:8]),
                **{a: hit(t) for a, t in times.items()}
            )
        )
    assert len(rows) == 1089
    groups = {}
    for name, group in [
        ("all", rows),
        ("short", [r for r in rows if r["duration"] <= 8]),
        ("base_miss", [r for r in rows if not r["base"]]),
    ]:
        keys = [r["key"] for r in group]
        totals = {a: sum(r[a] for r in group) for a in ["base", *"DSXRPTV"]}
        tests = {}
        for a, b in ("SD", "SX", "SR", "SP", "ST", "SV", "VD", "TD", "RD"):
            diff = np.array([r[a] - r[b] for r in group])
            tests[a + b] = dict(
                **inference(keys, diff),
                gain=int(sum(diff > 0)),
                loss=int(sum(diff < 0))
            )
        detail = {
            a: dict(
                replaced=sum(
                    len(set(r["times"][a]) - set(r["times"]["D"])) for r in group
                ),
                mean_minute_bins=float(
                    np.mean([len({int(t // 60) for t in r["times"][a]}) for r in group])
                ),
            )
            for a in "DSXRPTV"
        }
        groups[name] = dict(n=len(group), totals=totals, tests=tests, detail=detail)
        print(name, len(group), totals)
    passed = all(
        t["p"] < 0.05 and t["ci"][0] > 0
        for t in (groups["all"]["tests"][k] for k in ("SD", "SX"))
    )
    write(
        root / "report.json",
        dict(
            complete=True,
            passed=passed,
            at=reader.now(),
            design=DESIGN,
            groups=groups,
            cpu=cpu,
            counts=counts,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
