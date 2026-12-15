"""Balanced timing on the middle two video lengths of the 28-video transfer."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_deferred_transfer import BASE, CAPS, PHASES, freeze, read, reader, write
from script.run_deferred_transfer import DESIGN as TRANSFER
from script.run_recent_timing import report, work

ENTRY = "script/run_transfer_timing.py"
DESIGN = "b5f5cf9dd6104bf598c5ba924136a1c4b65b4eb5acad8b20c27e0eb4240829fe"


def prepare(out, base, costs):
    assert (
        reader.sha(base / "design.json") == BASE
        and reader.sha(costs / "design.json") == TRANSFER
    )
    cfg = read(base / "plan.json")
    selected = sorted(
        (c["n"], k, part) for part, v in cfg.items() for k, c in v["cases"].items()
    )[13:15]
    assert [n for n, _, _ in selected] == [2447, 2449]
    (out / "tapes").mkdir(parents=True)
    cases = {}
    path = None
    expected = {}
    for _, k, part in selected:
        cases[k] = cfg[part]["cases"][k]
        (out / "tapes" / k).symlink_to(base / (k + ".tape"))
        expected[k] = {}
        for w in CAPS:
            d = base / part / f"gpu-{w}"
            e = costs / part / f"gpu-{w}"
            for f, h in [(d, BASE), (e, TRANSFER)]:
                reader.clean.verify(f)
                assert reader.sha(f / "design.json") == h
                assert read(f / "cases.json")[k] == cases[k]
                q = read(f / "protocol.json")
                assert path is None or path == q["clip"]
                path = q["clip"]
            r = read(d / "shards/s0" / (k + ".json"))
            assert r["hashes"] == read(e / "shards/s0" / (k + ".json"))["hashes"]
            write(out / f"{w}-{k}.json", r)
            pred = read(e / "expected.json")[k]
            for i, a in [("I", "immediate"), ("D", "deferred")]:
                expected[k][i + str(w)] = pred[a]["totals"]["inputs"]
    assert sum(len(c["asks"]) for c in cases.values()) == 14
    write(out / "cases.json", cases)
    write(out / "predicted.json", expected)
    write(
        out / "protocol.json",
        {
            "at": reader.now(),
            "clip": path,
            "base": str(base),
            "costs": str(costs),
            "phases": dict(PHASES),
        },
    )
    freeze(out, design=DESIGN)


def check(out):
    assert (
        reader.sha(out / "design.json") == DESIGN
        and read(out / "control/queue_status.json")["state"] == "complete"
    )
    for k, expected in read(out / "predicted.json").items():
        rows = read(out / "shards/s0" / (k + ".json"))
        for name, cost in expected.items():
            assert sum(r["inputs"] for r in rows if r["arm"] == name) == cost
    report(out, 42)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=Path)
    p.add_argument("--costs", type=Path)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root, a.base.resolve(), a.costs.resolve())
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 5120
        reader.supervise(root, list(a.gpu))
    elif a.cmd == "work":
        work(root, PHASES, "area")
    else:
        check(root)
