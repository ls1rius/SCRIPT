"""LVBench matched readout, evaluate each distinct image set once per prompt."""

from pathlib import Path
import argparse, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_mini_qa import (
    reader,
    read,
    write,
    work,
    freeze,
    LEASE,
    packets,
    frame,
    Mini,
    mini_inputs,
)
from script.report_lv_diverse import select

ENTRY = "script/run_lv_diverse_qa.py"
DESIGN = "1f51021fd04ca51cfc542bfb7a4b09be37e9096910f90ace14e514db04c33c44"
ARMS = "DVSX"


def inputs(root):
    cfg = read(root / "design.json")
    baseline = ROOT / cfg["baseline"]
    loc = ROOT / cfg["localization"]
    assert reader.sha(loc / "report.json") == cfg["sha"]
    assert reader.sha(baseline / "design.json") == cfg["baseline_sha"]
    prev = baseline / "7b"
    assert reader.sha(prev / "queries.json") == cfg["queries_sha"]
    prior = read(prev / "queries.json")
    gate = next(iter(prior))
    jobs = {gate: prior[gate]}
    banks = {gate: prev / "banks" / gate}
    reference = read(prev / "reference.json")
    expected = {r["uid"]: r for r in read(loc / "report.json")["rows"]}
    mini = ROOT / read(baseline / "design.json")["mini"]
    _, dense, _ = mini_inputs(mini)
    spec = read(dense / "design.json")
    base = ROOT / spec["source"]
    assert reader.sha(base / "routes.json") == spec["routes_sha"]
    routes = read(base / "routes.json")
    candidates = {}
    for k, v in read(mini / "metrics.json").items():
        key = "mini_" + k
        path = mini / "states" / k
        assert (
            reader.sha(path) == v["sha"]
            and path.resolve() == (prev / "banks" / key).resolve()
        )
        data = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(data) == routes[k]["inputs"]
        with np.load(data) as z:
            text, ids = z["text"], z["uids"].tolist()
        choices, _ = select(Mini.restore(path.read_bytes()), text)
        for uid, choice in zip(ids, choices, strict=True):
            if uid not in prior.get(key, {}):
                continue
            q = prior[key][uid]
            views = {}
            aliases = {}
            owners = {}
            for a in ARMS:
                seq = choice[a]
                assert len(set(seq)) == 16 and seq[:8] == choice["D"][:8]
                if uid in expected:
                    assert seq == expected[uid]["times"][a]
                t = tuple(sorted(seq))
                aliases[a] = owners.setdefault(t, a)
                if a == "D":
                    assert list(t) == q["views"]["D"]
                elif aliases[a] == a:
                    views[a] = list(t)
            if views:
                jobs.setdefault(key, {})[uid] = dict(prompt=q["prompt"], views=views)
                banks[key] = path
            candidates[uid] = dict(key=k, aliases=aliases)
    assert len(candidates) == 1096 and set(candidates) == set(
        read(prev / "candidates.json")
    )
    return jobs, banks, candidates, reference


def report(root):
    from script.report_lv_coupling import per_question, stat
    from script.audit_lv_answers import verify

    cfg = read(root / "design.json")
    baseline = ROOT / cfg["baseline"]
    old = baseline / "7b"
    d = root / "7b"
    for p in [old, d]:
        reader.clean.verify(p)
        assert read(p / "control/queue_status.json")["state"] == "complete"
        assert (
            read(p / "shards/s0/progress.json")["completed"]
            == read(p / "protocol.json")["questions"]
        )
        assert read(p / "shards/s0/gate.json")["delta"] <= 0.05
    assert read(old / "protocol.json")["model"] == read(d / "protocol.json")["model"]
    jobs, banks, candidates, ref = inputs(root)
    assert (
        jobs == read(d / "queries.json")
        and candidates == read(d / "candidates.json")
        and ref == read(d / "reference.json")
    )
    assert all(p.resolve() == (d / "banks" / k).resolve() for k, p in banks.items())
    prev = read(old / "queries.json")
    src = ROOT / read(baseline / "design.json")["source"]
    eq = ROOT / read(src / "design.json")["eq"]
    gold = {r["uid"]: r["gold"] for r in read(eq / "7b_report.json")["rows"]}
    loc = {
        r["uid"]: r for r in read(ROOT / cfg["localization"] / "report.json")["rows"]
    }
    keys = []
    vals = {a: [] for a in ARMS}
    credit = {a: [] for a in ARMS}
    for u, c in candidates.items():
        keys.append(c["key"])
        k = "mini_" + c["key"]
        views = {}
        if u in jobs.get(k, {}):
            views = read(d / "shards/s0" / (u + ".json"))
            assert {a: v["presentation"] for a, v in views.items()} == jobs[k][u][
                "views"
            ]
        views["D"] = read(old / "shards/s0" / (u + ".json"))["D"]
        assert views["D"]["presentation"] == prev[k][u]["views"]["D"]
        assert len({v["tokens"] for v in views.values()}) == 1
        for a, b in c["aliases"].items():
            v = views[b]
            vals[a].append(per_question(v, gold[u], None)[0])
            logits = v["original"]
            best = max(logits)
            credit[a].append(
                (24 // logits.count(best)) if logits[gold[u]] == best else 0
            )
    y = {a: np.stack(v) for a, v in vals.items()}
    z = {a: np.array(v) for a, v in credit.items()}
    assert all(np.array_equal(z[a], y[a][:, :24].sum(1)) for a in ARMS)
    totals = {a: float(v.sum() / 24) for a, v in z.items()}
    assert totals["D"] == read(baseline / "report.json")["totals"]["D"]
    tests = {}
    transitions = {}
    for a, b in ["VD", "SD", "SX", "VS"]:
        t = stat(keys, y[a] - y[b])
        verify(keys, z[a] - z[b], 24, t["mean_rule"])
        tests[a + b] = t
        groups = {}
        for i, (u, c) in enumerate(candidates.items()):
            if c["aliases"][a] == c["aliases"][b]:
                continue
            tag = str(loc[u][a]) + str(loc[u][b]) if u in loc else "untimed"
            g = groups.setdefault(tag, dict(n=0, net24=0))
            g["n"] += 1
            g["net24"] += int(z[a][i] - z[b][i])
        assert sum(g["net24"] for g in groups.values()) == int((z[a] - z[b]).sum())
        transitions[a + b] = groups
    win = (
        lambda k: tests[k]["mean_rule"]["ci"][0] > 0
        and tests[k]["mean_rule"]["p"] < 0.05
    )
    write(
        root / "report.json",
        dict(
            design=DESIGN,
            at=reader.now(),
            complete=True,
            n=len(keys),
            totals=totals,
            tests=tests,
            transitions=transitions,
            passed=win("VD"),
            state_passed=win("SD") and win("SX"),
        ),
    )
    print(totals, win("VD"))


def prepare(root):
    jobs, banks, candidates, reference = inputs(root)
    d = root / "7b"
    (d / "banks").mkdir(parents=True)
    for k, p in banks.items():
        (d / "banks" / k).symlink_to(p.resolve(strict=True))
    for f, o in [
        ("queries", jobs),
        ("candidates", candidates),
        ("reference", reference),
    ]:
        write(d / (f + ".json"), o)
    write(
        d / "protocol.json",
        {
            "at": reader.now(),
            "size": "7b",
            "lease": LEASE["7b"],
            "questions": sum(map(len, jobs.values())),
            "model": str(reader.MODEL_7B),
        },
    )
    freeze(d, design=DESIGN)
    print("ready", len(candidates), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    d = a.out.resolve()
    assert reader.sha(d / "design.json") == DESIGN
    if a.cmd == "prepare":
        prepare(d)
    elif a.cmd == "report":
        report(d)
    elif a.cmd == "supervise":
        assert a.gpu
        reader.ROOT = d / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = LEASE["7b"]
        reader.supervise(d, list(a.gpu))
    else:
        reader.MODEL = reader.MODEL_7B
        assert str(reader.MODEL) == read(d / "protocol.json")["model"]
        work(
            d,
            per_gpu="18GiB",
            reference=read(d / "reference.json"),
            archive_loader=packets,
            decode_frame=frame,
        )
