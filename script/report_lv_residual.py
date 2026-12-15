"""Rebuild score corrections by dense pair masks before localization evaluation."""

from pathlib import Path
import sys, numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_residual import (
    read,
    write,
    reader,
    source,
    batches,
    DESIGN,
    ARMS,
    ROOM,
    COUNT,
)
from script.report_lv_gap import compare
from script.audit_lv_answers import verify


def audit(obj, q, ids, jobs):
    records = obj.records()
    order = np.argsort([obj.ordinal(i) for i in range(COUNT)])
    idx = np.array([obj.ordinal(j) for j in order])
    time = records["ms"][idx] / 1000
    raw = records["raw"][:, :2].astype(int) @ np.array([16, 1])
    st = records["state"][idx, :2].astype(int)
    h = []
    for i in idx:
        window = raw[max(i - 4, 0) : i + 1].tolist()
        h.append(max(window[::-1], key=window.count))
    codes = dict(
        H=np.array(h),
        A=raw[idx],
        X=np.roll(h, 192),
        P=np.where(st.all(1), st @ np.array([16, 1]), h),
    )
    x = np.array(
        [np.frombuffer(obj.slot(i), np.int8, offset=4 + ROOM) for i in order],
        np.float32,
    )
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    similar = x @ x.T >= 0.90
    score = q @ x.T
    values = {"V": score}
    for a, c in codes.items():
        pairs = (c[:, None] == c).astype(float)
        np.fill_diagonal(pairs, 0.0)
        y = score.astype(float)
        values[a] = y - (y - y.mean(1, keepdims=True)) @ pairs / (4 + pairs.sum(0))
    for a, base in [("G", obj.matrix()), ("I", x)]:
        m = base.astype(float).sum(axis=0)
        values[a] = q.astype(float) @ x.astype(float).T - np.outer(q @ m, x @ m) / (
            m @ m
        )
    details = {}
    for i, uid in enumerate(ids):
        ranked = np.argsort(-score[i], kind="stable")
        depth = np.argsort(ranked) + 1
        choices = jobs[uid]["times"]
        assert choices["D"] == time[ranked[:16]].tolist()
        details[uid] = {"D": 16}
        for a, v in values.items():
            priority = np.argsort(-v[i], kind="stable")
            selected = ranked[:8].tolist()
            blocked = similar[selected].any(0)
            while len(selected) < 16:
                eligible = priority[~blocked[priority]]
                if not len(eligible):
                    break
                selected.append(eligible[0])
                blocked |= similar[eligible[0]]
            result = list(dict.fromkeys(selected + priority.tolist()))[:16]
            assert time[result].tolist() == choices[a], (a, uid, result, choices[a])
            details[uid][a] = int(max(depth[result]))
    return details


def stats(rows):
    keys = [r["key"] for r in rows]
    d = {}
    for a in ARMS:
        d[a] = dict(
            hit=sum(r[a] for r in rows),
            exchanges=sum(r["replace"][a] for r in rows),
            mean_max_rank=float(np.mean([r["depth"][a] for r in rows])),
        )
    tests = {}
    for a, b in ["HV", "HX", "HA", "HD", "PV", "GV", "IV", "AV", "XV", "GD", "ID"]:
        diff = np.array([r[a] - r[b] for r in rows])
        t = compare(keys, diff)
        verify(keys, diff, 1, t)
        tests[a + b] = t
    return dict(n=len(rows), stats=d, tests=tests)


def main(root):
    prior, mini, spec, _ = source(root)
    obj = read(root / "choices.json")
    assert obj["design"] == DESIGN
    jobs = obj["jobs"]
    depth = {}
    for k, state, ids, q in batches(root):
        assert all(jobs[u]["key"] == k for u in ids)
        depth.update(audit(state, q, ids, jobs))
    assert len(depth) == len(jobs) == 1274
    labels = {
        r["uid"]: r["interval"]
        for r in read(ROOT / spec["labels"])["rows"]
        if not r["clock"] and r["interval"] is not None
    }
    refs = {r["uid"]: r for r in read(prior / "report.json")["rows"]}
    storage = {r["uid"]: r["dense"] for r in read(mini / "report.json")["rows"]}
    rows = []
    for uid, r in refs.items():
        v = jobs[uid]["times"]
        assert all(v[a] == r["times"][a] for a in "DV")
        lo, hi = labels[uid]
        hits = {a: int(any(lo <= t < hi for t in v[a])) for a in ARMS}
        assert (
            hits["D"] == r["D"]
            and hits["V"] == r["V"]
            and max(hits.values()) <= storage[uid]
        )
        rows.append(
            dict(
                uid=uid,
                key=r["key"],
                duration=hi - lo,
                depth=depth[uid],
                replace={a: len(set(v[a]) - set(v["V"])) for a in ARMS},
                **hits
            )
        )
    assert len(rows) == 1089
    full = stats(rows)
    short = stats([r for r in rows if r["duration"] <= 8])
    passed = all(
        full["tests"][k]["ci"][0] > 0 and full["tests"][k]["p"] < 0.05
        for k in ["HV", "HX"]
    )
    write(
        root / "report.json",
        dict(
            complete=True,
            design=DESIGN,
            choices=reader.sha(root / "choices.json"),
            passed=passed,
            all=full,
            short=short,
            rows=rows,
        ),
    )
    print(passed, full["stats"])
    for k, t in full["tests"].items():
        print(k, t["gain"], t["loss"], round(t["p"], 4))
    print({a: d["hit"] for a, d in short["stats"].items()})


if __name__ == "__main__":
    main(Path(sys.argv[1]))
