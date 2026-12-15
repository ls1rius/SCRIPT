"""Audit nested retrieval gains and paired answers at a fixed persistent byte budget."""

import argparse
import heapq
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import itertools

from script.read_double_grid import ARMS, DoubleGrid, inputs, read, reader, write
from script.report_reference_mask import contrast
from script_core.nested_memory import rank


def cost(n, cap):
    heap = []
    vals = [0]
    for i in range(n):
        r = -rank(i)
        vals.append(vals[-1])
        if len(heap) < cap or r > heap[0]:
            vals[-1] += 1
            if len(heap) == cap:
                heapq.heappop(heap)
            heapq.heappush(heap, r)
    return vals


def compare(rows, arms):
    return {
        "n": len(rows),
        "totals": {a: sum(r["ok"][a] for r in rows) for a in arms},
        "contrasts": {
            a + "-" + b: contrast(rows, {a: 1, b: -1})
            for a, b in itertools.pairwise(arms)
        },
    }


def locate(root):
    records = inputs(root)
    sizes = {
        k: DoubleGrid.restore(p.read_bytes()).n for k, (p, _, _) in records.items()
    }
    work = {str(c): cost(max(sizes.values()), c) for c in (192, 384)}
    calls = {k: sum(v[n] for n in sizes.values()) for k, v in work.items()}
    assert calls["192"] == 63242
    rows = []
    live = {}
    max_diff = 0
    for k, (path, part, qs) in records.items():
        x = DoubleGrid.restore(path.read_bytes())
        assert len(x.storage) == 1048324
        path0 = path.parent / (k + ".build.json")
        build = read(path0)
        if build["checked"]:
            assert work["384"][x.n] == build["accepted"]
            live[k] = [x.n, build["accepted"]]
        pred = read(path.parent / (k + ".json"))
        max_diff = max(max_diff, pred["max_diff"])
        gold = read(Path(read(part / "protocol.json")["old"]) / "evaluation.json")
        times = x.times()
        pools = {"192": [times[j] for j in build["sub"]], "384": times}
        for u, q in qs.items():
            g = gold[u]
            assert g["video"] == k
            if not g["bounds"]:
                continue
            lo, hi = g["bounds"]
            targets = {
                a: {t for t in pool if lo <= t < hi} for a, pool in pools.items()
            }
            assert targets["192"] <= targets["384"]
            selections = q["selections"]
            ok = {}
            for a in pools:
                ok["stored" + a] = int(bool(targets[a]))
                ok["read" + a] = int(bool(targets[a] & set(selections["low" + a])))
            assert not (
                ok["read384"]
                and not ok["read192"]
                and not (targets["384"] - targets["192"])
            )
            rows.append(
                {
                    "key": k,
                    "uid": u,
                    "ok": ok,
                    "short": hi - lo <= 60,
                    "target_counts": {a: len(v) for a, v in targets.items()},
                    "shared": len(
                        set(selections["low192"]) & set(selections["low384"])
                    ),
                }
            )
    assert len(live) == 4 and len(rows) == 1089 and sum(r["short"] for r in rows) == 754
    result = {
        "at": reader.now(),
        "complete": True,
        "arrivals": sum(sizes.values()),
        "calls": calls,
        "replay": live,
        "max_score_error": max_diff,
        "rows": rows,
    }
    for tag, f in [("all", None), ("short", True), ("long", False)]:
        subset = [r for r in rows if f is None or r["short"] == f]
        rec = {t: compare(subset, [t + "384", t + "192"]) for t in ["stored", "read"]}
        fresh = [
            r["ok"] for r in subset if r["ok"]["stored384"] and not r["ok"]["stored192"]
        ]
        rec.update(
            newly_stored=len(fresh),
            read_new=sum(r["read384"] for r in fresh),
            shared=float(np.mean([r["shared"] for r in subset])),
        )
        result[tag] = rec
        print(tag, rec)
    assert (
        result["all"]["read"]["totals"]["read192"] == 428
        and result["all"]["stored"]["totals"]["stored192"] == 724
    )
    write(root / "localization.json", result)


def report(root):
    records = inputs(root)
    gold = {
        part: read(Path(read(part / "protocol.json")["old"]) / "evaluation.json")
        for part in {p for _, p, _ in records.values()}
    }
    loc = read(root / "localization.json")
    short = {r["uid"] for r in loc["rows"] if r["short"]}
    rows = []
    gates = []
    for d in sorted(root.glob("qa-*")):
        reader.clean.verify(d)
        assert read(d / "control/queue_status.json")["state"] == "complete"
        folder = d / "shards/s0"
        gates.append(read(folder / "gate.json")["delta"])
        for k, qs in read(d / "queries.json").items():
            _, part, orig = records[k]
            assert qs == orig
            for u, q in qs.items():
                z = read(folder / (u + ".json"))
                assert tuple(z) == ARMS
                z["base"] = read(part / "shards/s0" / (u + ".json"))["key8"]
                pred = {}
                for a, x in z.items():
                    assert (
                        x["times"] == q["selections"][a if a in ARMS else "low192"]
                        and x["image_tokens"] == 1344
                        and np.isfinite(x["raw"]).all()
                    )
                    pred[a] = "ABCD"[np.argmax(x["raw"])]
                rows.append(
                    {
                        "uid": u,
                        "key": k,
                        "short": u in short,
                        "pred": pred,
                        "ok": {
                            a: int(ans == gold[part][u]["answer"])
                            for a, ans in pred.items()
                        },
                    }
                )
    assert (
        len(rows) == len({r["uid"] for r in rows}) == 1096
        and len(gates) == 4
        and max(gates) <= 0.05
    )
    result = {"at": reader.now(), "complete": True, "rows": rows, "gates": gates}
    for tag, s in [("all", rows), ("short", [r for r in rows if r["short"]])]:
        rec = compare(s, ["low384", "low192", "base"])
        rec["primary"] = contrast(s, {"low384": 1, "base": -1})
        print(tag, rec)
        result[tag] = rec
    write(root / "report.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["locate", "report"])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    (locate if a.cmd == "locate" else report)(a.out.resolve())
