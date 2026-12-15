"""Transfer the frozen NLQ training prior without adjusting the time scale on LVBench."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_interval_read import (
    choices,
    contrast,
    posterior,
    read,
    reader,
    solve,
    write,
)
from script_core.clock_query import target
from script_core.packet_key8 import Key8

DESIGN = "065da3f815940c25f91a08fa6757dc8017ee4ea0d8003bac27efe20683b68116"


def summarize(rows):
    arms = list(rows[0]["ok"])
    return {
        "n": len(rows),
        "stored": sum(bool(r["slots"]) for r in rows),
        "totals": {a: sum(r["ok"][a] for r in rows) for a in arms},
        "comparisons": {a: contrast(rows, {"dp": 1, a: -1}) for a in arms if a != "dp"},
    }


def run(root):
    plan = read(root / "design.json")
    assert reader.sha(root / "design.json") == DESIGN
    lengths = ROOT / plan["lengths"]
    hist = {int(k): v for k, v in read(lengths / "readouts.json")["histogram"].items()}
    assert sum(hist.values()) == 1028
    blind, _ = solve(posterior(np.zeros(192), hist), 16)
    base = ROOT / plan["source"]
    gpu = base / "gpu"
    reader.clean.verify(gpu)
    assert read(gpu / "report.json")["complete"]
    d = gpu / "shards/s0"
    builds = read(d / "builds.json")
    labels = {}
    candidates = {}
    for part in sorted(base.glob("part-*")):
        reader.clean.verify(part)
        gold = read(Path(read(part / "protocol.json")["old"]) / "evaluation.json")
        for k, qs in read(part / "queries.json").items():
            path = d / f"{k}.key8"
            assert reader.sha(path) == builds[k]["sha"]
            bank = Key8.restore(path.read_bytes())
            rec = read(d / f"{k}.json")
            assert bank.times() == rec["times"] and rec["uids"] == list(qs)
            times = bank.times()
            for i, (u, q) in enumerate(qs.items()):
                if target(q["query"]) is not None:
                    continue
                sels, masses = choices(np.array(rec["key8"][i]), hist, blind)
                assert [times[j] for j in sels["raw"]] == q["selections"]["key8"]
                assert u not in candidates
                candidates[u] = {"key": k, "uid": u, "ids": sels, "mass": masses}
                labels[u] = gold[u], times
    assert len(candidates) == 1096
    write(root / "readouts.json", {"prior": hist, "rows": candidates})
    rows = []
    for u, r in candidates.items():
        g, ts = labels[u]
        assert g["video"] == r["key"]
        if not g["bounds"]:
            continue
        lo, hi = g["bounds"]
        assert hi > lo
        valid = {j for j, t in enumerate(ts) if lo <= t < hi}
        rows.append(
            {
                **r,
                "width": hi - lo,
                "slots": len(valid),
                "ok": {
                    a: int(bool(valid.intersection(ids))) for a, ids in r["ids"].items()
                },
            }
        )
    allrows = summarize(rows)
    short = summarize([r for r in rows if r["width"] <= 60])
    primary = allrows["comparisons"]["raw"]
    passed = primary["ci_pp"][0] > 0 and primary["video_sign_flip_p"] < 0.05
    write(
        root / "report.json",
        {
            "complete": True,
            "at": reader.now(),
            "run_qa": passed,
            "all": allrows,
            "short": short,
            "rows": rows,
        },
    )
    print(allrows["n"], allrows["totals"], primary, short["n"], short["totals"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
