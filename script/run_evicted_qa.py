"""Read actual surviving images using compact eviction history."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_index_route import DESIGN as PRIOR
from script.run_index_route import (
    LEASE,
    Key8,
    archive,
    freeze,
    read,
    reader,
    work,
    write,
)

DESIGN = "602a494b6397296a2eff5e20c834c61d9add9875a521984dd38f51b0c0e2bc68"
ENTRY = "script/run_evicted_qa.py"


from script.run_evicted_keys import restore


def inputs(root):
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    assert reader.sha(src / "design.json") == PRIOR
    group = read(src / "7b/routes.json")
    cache = ROOT / cfg["cache"]
    hist = ROOT / cfg["history"]
    jobs, banks, candidates = {}, {}, {}
    reference = None
    for k, meta in read(hist / "report.json")["metrics"].items():
        path = hist / "states" / k
        assert reader.sha(path) == meta["sha"]
        bank, time, h = restore(path.read_bytes())
        clean = cache / "banks" / (k + ".K")
        assert clean.read_bytes() == bank.storage
        live = np.asarray(bank.times())
        with np.load(cache / "gpu/shards/s0" / (k + ".npz")) as z:
            text = z["text"]
            uids = z["uids"].tolist()
        x = bank.matrix().astype(np.float32)
        top = np.argsort(
            -(text @ (x / np.linalg.norm(x, axis=1, keepdims=True)).T), kind="stable"
        )[:, :16]
        ext = np.argsort(-(text @ h.T), kind="stable")[:, :4]
        name = "index_" + k
        for i, u in enumerate(uids):
            c = group[u]
            assert c["key"] == k
            if c["clock"]:
                continue
            banks[name] = clean
            block = jobs.setdefault(name, {})
            if reference is None:
                gate = read(src / "7b/shards/s0" / ("KN_" + u + ".json"))["read"]
                orig = c["routed"]["K"]
                assert gate["presentation"] == orig
                reference = dict(times=orig, raw=gate["raw"], uid="anchor")
                block["anchor"] = dict(prompt=c["prompt"], views=dict(matched=orig))
            views = {"K": sorted(live[top[i]].tolist())}
            for a, t in [("N", time), ("S", np.roll(time, len(time) // 2))]:
                chosen = top[i, :12].tolist()
                for target in t[ext[i]]:
                    chosen.append(
                        min(
                            (j for j in range(192) if j not in chosen),
                            key=lambda j: abs(live[j] - target),
                        )
                    )
                views[a] = sorted(live[chosen].tolist())
                assert len(set(views[a])) == 16
            block[u] = dict(prompt=c["prompt"], views=views)
            candidates[u] = dict(key=k)
    assert len(candidates) == 1096
    return jobs, banks, candidates, reference


def report(root):
    from script.report_lv_coupling import per_question, stat

    d = root / "7b"
    f = d / "shards/s0"
    reader.clean.verify(d)
    assert read(d / "control/queue_status.json")["state"] == "complete"
    assert (
        read(f / "progress.json")["completed"] == 1097
        and read(f / "gate.json")["delta"] <= 0.05
    )
    jobs, banks, candidates, ref = inputs(root)
    assert jobs == read(d / "queries.json") and ref == read(d / "reference.json")
    assert all(p.resolve() == (d / "banks" / k).resolve() for k, p in banks.items())
    src = ROOT / read(root / "design.json")["source"]
    eq = ROOT / read(src / "design.json")["eq"]
    gold = {r["uid"]: r["gold"] for r in read(eq / "7b_report.json")["rows"]}
    scores = {a: [] for a in "KNS"}
    keys = []
    for u, c in candidates.items():
        k = c["key"]
        keys.append(k)
        res = read(f / (u + ".json"))
        assert {a: v["presentation"] for a, v in res.items()} == jobs["index_" + k][u][
            "views"
        ]
        assert len({v["tokens"] for v in res.values()}) == 1
        for a in scores:
            scores[a].append(per_question(res[a], gold[u], None)[0])
    y = {a: np.stack(v) for a, v in scores.items()}
    tests = {a: stat(keys, y["N"] - y[a]) for a in "KS"}
    totals = {a: float(v[:, :24].sum() / 24) for a, v in y.items()}
    passed = all(
        t["mean_rule"]["ci"][0] > 0 and t["mean_rule"]["p"] < 0.05
        for t in tests.values()
    )
    write(
        root / "report.json",
        dict(
            at=reader.now(),
            complete=True,
            passed=passed,
            n=len(keys),
            tests=tests,
            totals=totals,
            design=DESIGN,
        ),
    )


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
            "questions": 1097,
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
            archive_loader=archive,
        )
