"""Development localization comparison on the frozen gate-B trigger set."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_stream_probe import guard, stats, predict, gold_labels, read, write, reader
from script.plan_gap_locate import OPTION_ALL, s_read
from script.plan_holdout_replay import DENSE, REPLAY

ARMS = "SMCKXR"


def main(d):
    f = guard(d / "7b")
    plans = read(d / "plans.json")
    assert reader.sha(d / "plans.json") == read(d / "plans_seal.json")["sha"]
    aliases = read(d / "aliases.json")
    reuse = read(OPTION_ALL / "reuse.json")
    labels = gold_labels(ROOT / read(OPTION_ALL / "design.json")["baseline"])
    spans = {r["uid"]: r["interval"] for r in read(ROOT / read(DENSE / "design.json")["labels"])["rows"]
             if r["interval"] and not r["clock"]}
    ts_cache = {}
    keys, ok, rows = [], [], []
    hits = {a: 0 for a in ARMS}
    for u in sorted(plans, key=int):
        v = plans[u]
        g = labels[u]
        m = read(REPLAY / "7b/shards/s0" / (u + ".json"))["M"]
        mine = read(f / (u + ".json")) if (f / (u + ".json")).exists() else {}
        item = dict(S=s_read(reuse, u), M=m)
        for a in "CKXR":
            tag = aliases[u][a]
            item[a] = m if tag == "M" else mine[tag]
        assert len({x["tokens"] for x in item.values()} | set()) >= 1
        o = {a: (predict(item[a], g) == g).astype(int) for a in ARMS}
        keys.append(v["key"])
        ok.append(np.stack([o[a] for a in ARMS]))
        row = dict(uid=u, key=v["key"], correct={a: float(x.mean()) for a, x in o.items()})
        if u in spans:
            k = v["key"]
            if k not in ts_cache:
                with np.load(DENSE / "gpu/shards/s0" / (k + ".npz")) as z:
                    ts_cache[k] = z["ts"] / 1000
            lo, hi = spans[u]
            t = ts_cache[k]
            row["hit"] = {a: int(any(lo <= t[i] < hi for i in v[a])) for a in ARMS}
            for a in ARMS:
                hits[a] += row["hit"][a]
        rows.append(row)
    x = np.stack(ok)
    assert x.shape == (479, 6, 24)
    totals = {a: float(x[:, i].sum() / 24) for i, a in enumerate(ARMS)}
    tests = {}
    idx = {a: i for i, a in enumerate(ARMS)}
    for a, b in [("C", "X"), ("C", "M"), ("K", "M"), ("R", "M"), ("X", "M"), ("M", "S"), ("C", "S"), ("K", "S"), ("R", "S")]:
        delta = x[:, idx[a]] - x[:, idx[b]]
        t = stats(keys, delta)
        t.update(gain=float((delta > 0).sum() / 24), loss=float((delta < 0).sum() / 24))
        tests[a + "-" + b] = t
    nets = {a: totals[a] - totals["M"] for a in "CKR"}
    best = max(nets, key=nets.get)
    chosen = best if nets[best] > 5 else "M"
    result = dict(complete=True, questions=479, totals=totals, tests=tests,
                  selection=dict(nets_over_M=nets, best=best, chosen=chosen,
                                 targeting_supported=bool(tests["C-X"]["net"] > 0)),
                  interval_hits=dict(labeled=sum("hit" in r for r in rows), **hits),
                  anchor_gate=read(f / "gate.json"))
    print(json.dumps({k: v for k, v in result.items() if k != "tests"}, indent=1))
    print({k: (round(v["net"], 2), round(v["p"], 4), [round(c, 2) for c in v["ci"]]) for k, v in tests.items()})
    write(d / "report.json", dict(result, rows=rows))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
