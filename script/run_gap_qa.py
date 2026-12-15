"""Timed QA with dense-query selection subject to all-duration coverage."""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_gap_floor import inputs
from script.report_cell_capacity import append_scores, compare_arms
from script.run_cell_capacity import (
    OLD,
    collect,
    prepare_shards,
    read,
    reader,
    work,
    write,
)
from script_core.clock_query import target

DESIGN = "2551cc96f678e23f385f09a749e4a837facf0d405be9a3b8ec4937a3626c2065"
ENTRY = "script/run_gap_qa.py"
NEW = ("floor", "equal", "rotated_floor")
EFFECTS = {
    "global": {"floor": 1, "k192": -1},
    "equal": {"floor": 1, "equal": -1},
    "anchor": {"floor": 1, "k64": -1},
    "pair": {"floor": 1, "rotated_floor": -1},
    "interaction": {"floor": 1, "rotated_floor": -1, "k192": -1, "rotated": 1},
}


def cases(root):
    assert reader.sha(root / "design.json") == DESIGN
    plan = read(root / "design.json")
    audit = ROOT / plan["audit"]
    assert reader.sha(audit / "choices.json") == plan["selection_sha"]
    report = read(audit / "report.json")
    assert report["complete"] and report["run_qa"]
    _, _, spec = inputs(audit)
    raw = read(audit / "choices.json")["lv"]
    data, src = collect(ROOT / spec["source"])
    assert data.keys() == raw.keys()
    for key, qs in data.items():
        r = raw[key]
        meta = read(src[key] / "sources.json")[key]
        times = [x / 1000 for x in r["ticks"]]
        assert times == meta["grids"]["k192"] and qs.keys() == r["queries"].keys()
        for uid, q in qs.items():
            z = q["selections"]
            donor = meta["rotation"][uid]
            assert donor != uid and z["rotated"] == qs[donor]["selections"]["k192"]
            pos = r["queries"][uid]["pos"]
            for a in ("k64", "k192", "winner"):
                assert z[a] == [times[j] for j in pos[a]]
            for a in ("floor", "equal"):
                z[a] = [times[j] for j in pos[a]]
                assert len(z[a]) == 16 and sorted(set(z[a])) == z[a]
                assert len(set(z[a]) - set(z["k64"])) == r["queries"][uid]["changed"]
            z["rotated_floor"] = [times[j] for j in r["queries"][donor]["pos"]["floor"]]
        assert Counter(tuple(q["selections"]["floor"]) for q in qs.values()) == Counter(
            tuple(q["selections"]["rotated_floor"]) for q in qs.values()
        )
    return data, src


def summarize(rows, detail=False):
    stats = compare_arms(rows, detail, OLD + NEW, EFFECTS, "global")
    v = stats["tests"]["equal"]
    stats["supports_constraint"] = (
        stats["passed"] and v["ci_pp"][0] > 0 and v["video_sign_flip_p"] < 0.05
    )
    return stats


def report(root):
    data, src = cases(root)
    rows = [
        {
            "uid": u,
            "key": k,
            "clock": target(q["prompt"].split("(A)")[0].strip()) is not None,
        }
        for k, qs in data.items()
        for u, q in qs.items()
    ]
    assert sum(r["clock"] for r in rows) == 178
    gates = append_scores(root, data, src, rows, DESIGN, NEW)
    stats = summarize(rows, True)
    assert [stats["totals"][a] for a in OLD] == [447, 508, 535, 438]
    res = {
        "design": DESIGN,
        "at": reader.now(),
        "gates": gates,
        "complete": True,
        "all": stats,
        "rows": rows,
    }
    for tag, flag in [("clock", True), ("nonclock", False)]:
        res[tag] = summarize([r for r in rows if r["clock"] == flag])
    write(root / "report.json", res)
    print(stats["totals"], stats["tests"]["global"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report", "watch"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    out = a.out.resolve()
    if a.cmd == "prepare":
        prepare_shards(out, *cases(out), DESIGN, NEW)
    elif a.cmd == "supervise":
        assert a.gpu
        reader.ROOT = out / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 21504
        reader.supervise(out, list(a.gpu))
    elif a.cmd == "work":
        reader.clean.verify(out)
        work(out)
    else:
        if a.cmd == "watch":
            while True:
                paths = [
                    out / f"qa-{i}" / "control/queue_status.json" for i in range(2)
                ]
                status = [read(f)["state"] if f.exists() else "waiting" for f in paths]
                if "failed" in status:
                    raise RuntimeError(status)
                if status == ["complete", "complete"]:
                    break
                time.sleep(15)
        report(out)
