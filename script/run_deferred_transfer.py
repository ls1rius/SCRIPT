"""Transfer two fixed encoding orders onto all three new video streams."""

import argparse
import shutil
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_recent_defer import replay, schedule
from script.check_recent_defer import verify_case
from script.run_recent_defer import CAPS, freeze, read, reader, work, write
from script.run_recent_replica import CHUNKS, PHASES
from script.run_recent_replica import DESIGN as BASE
from script_core.recent_defer import choose_area

ENTRY = "script/run_deferred_transfer.py"
DESIGN = "cb09b5b35c84119b7023c53eab1c0626edffa397a043931122404fe2ffe11d91"
POLICY = {8: "longest", 32: "area"}


def predict(sizes, w, stops, drops):
    base = replay(sizes, w, stops, drops, "immediate")
    assert base["totals"]["encoded"] == len(sizes)
    impl = replay(
        sizes,
        w,
        stops,
        drops,
        "longest",
        CAPS[w],
        choose_area if POLICY[w] == "area" else None,
    )
    impl["totals"].setdefault("skipped", 0)
    assert impl["backlog"] <= CAPS[w] and max(impl["query_batches"]) <= CAPS[w] // 4
    return {"immediate": base, "deferred": impl}


def simulate(job):
    root, src, k, c, drops = job
    raw = read(root / (k + ".json"))
    assert raw["source"] == reader.sha(src / (k + ".tape"))
    sizes = raw["sizes"]
    assert len(sizes) == c["n"]
    stops = {len(sizes)} | {
        q["start"] + d for q in c["asks"].values() for _, d in PHASES
    }
    assert min(stops) >= 192 and max(stops) == len(sizes)
    return k, {w: predict(sizes, w, stops, drops[w]) for w in CAPS}


def prepare(root, src, part):
    assert (
        reader.sha(root / "design.json") == DESIGN
        and reader.sha(src / "design.json") == BASE
    )
    chunk = root / part
    chunk.mkdir()
    shutil.copyfile(root / "design.json", chunk / "design.json")
    cases = read(src / "plan.json")[part]["cases"]
    n = max(c["n"] for c in cases.values())
    drops = {w: schedule(n, w) for w in CAPS}
    with ProcessPoolExecutor(3) as pool:
        data = dict(
            pool.map(simulate, [(root, src, k, c, drops) for k, c in cases.items()])
        )
    for w in CAPS:
        baseline = src / part / f"gpu-{w}"
        reader.clean.verify(baseline)
        p = read(baseline / "protocol.json")
        assert reader.sha(baseline / "design.json") == BASE
        assert (
            read(baseline / "cases.json") == cases
            and p["phases"] == dict(PHASES)
            and p["reserve"] == w
        )
        out = chunk / f"gpu-{w}"
        (out / "tapes").mkdir(parents=True)
        for k in cases:
            assert (baseline / "tapes" / k).samefile(src / (k + ".tape"))
            (out / "tapes" / k).symlink_to(src / (k + ".tape"))
        write(out / "cases.json", cases)
        write(out / "expected.json", {k: v[w] for k, v in data.items()})
        write(
            out / "protocol.json",
            {
                "at": reader.now(),
                "clip": p["clip"],
                "reserve": w,
                "cap": CAPS[w],
                "policy": POLICY[w],
                "baseline": str(baseline),
                "phases": dict(PHASES),
            },
        )
        freeze(out, design=DESIGN)


def report(root, src, parts):
    assert (
        reader.sha(root / "design.json") == DESIGN
        and reader.sha(src / "design.json") == BASE
    )
    results = {}
    for w in CAPS:
        rows = {}
        peak = pending = 0
        for part in parts:
            out = root / part / f"gpu-{w}"
            base = src / part / f"gpu-{w}"
            for f, h in [(base, BASE), (out, DESIGN)]:
                reader.clean.verify(f)
                assert (
                    reader.sha(f / "design.json") == h
                    and read(f / "control/queue_status.json")["state"] == "complete"
                )
            p = read(out / "protocol.json")
            assert (
                Path(p["baseline"]) == base
                and p["policy"] == POLICY[w]
                and p["cap"] == CAPS[w]
            )
            cases = read(out / "cases.json")
            assert cases == read(base / "cases.json") and set(cases).isdisjoint(rows)
            pred = read(out / "expected.json")
            for k, c in cases.items():
                assert (out / "tapes" / k).samefile(base / "tapes" / k)
                e = pred[k]["deferred"]
                rows[k] = verify_case(
                    base,
                    out,
                    k,
                    c,
                    e,
                    pred[k]["immediate"],
                    w,
                    CAPS[w],
                    PHASES,
                    POLICY[w],
                )
                peak = max(peak, e["peak"])
                pending = max(pending, max(e["query_batches"]))
        totals = sum((Counter(v) for v in rows.values()), Counter())
        assert totals["reads"] == 3 * sum(CHUNKS[t][2] for t in parts)
        assert totals["encoded"] + totals["skipped"] == sum(CHUNKS[t][1] for t in parts)
        assert len(rows) == sum(CHUNKS[t][0] for t in parts)
        results[str(w)] = {
            "exact": True,
            "rows": rows,
            "totals": dict(totals),
            "peak": peak,
            "max_read_batches": pending,
            "fewer_inputs": sum(
                v["inputs"] < v["immediate_inputs"] for v in rows.values()
            ),
        }
        print(w, parts, totals, peak, pending, flush=True)
    assert (
        results["8"]["totals"]["immediate_inputs"]
        == results["32"]["totals"]["immediate_inputs"]
    )
    write(
        (root if len(parts) > 1 else root / parts[0]) / "report.json",
        {"at": reader.now(), "parts": parts, "complete": True, "results": results},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=Path)
    p.add_argument("--chunk", choices=list(CHUNKS))
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root, a.base.resolve(), a.chunk)
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 5120
        reader.supervise(root, list(a.gpu))
    elif a.cmd == "work":
        work(root, PHASES)
    else:
        report(root, a.base.resolve(), [a.chunk] if a.chunk else list(CHUNKS))
