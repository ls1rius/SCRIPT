"""Compare two one-second perturbations, keeping all blocked queries in the paired test."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_mix_phase import DESIGN, PHASES, build, read, reader
from script.report_mixed import evidence, stats, tied, watch, write


def group(rows, p):
    first = p + "_first"
    second = p + "_second"
    mix = p + "_mix"
    active = [r for r in rows if len(r["active"][p]) == 2]
    return {
        "first_active": sum("first" in r["active"][p] for r in rows),
        "second_active": sum("second" in r["active"][p] for r in rows),
        "difference": stats(rows, {second: 1, first: -1}),
        "both_eligible": stats(active, {second: 1, first: -1}),
        "first_loss": stats(rows, {mix: 1, first: -1}),
        "second_loss": stats(rows, {mix: 1, second: -1}),
        "residual_global": stats(rows, {first: 1, p + "_global": -1}),
        "residual_uniform": stats(rows, {first: 1, p + "_uniform": -1}),
    }


def report(root):
    parts, tasks, imgs, details, _, refs = build(root)
    assert read(root / "details.json") == details
    parent = ROOT / read(root / "design.json")["source"]
    upstream = read(parent / "report.json")
    old = {(x["uid"], x["phase"]): x for x in upstream["rows"]}
    results = {}
    calls = 0
    for i, keys in enumerate(parts):
        out = root / f"part-{i}"
        reader.clean.verify(out)
        assert (
            reader.sha(out / "design.json") == DESIGN
            and read(out / "control/queue_status.json")["state"] == "complete"
        )
        assert read(out / "cases.json") == {k: tasks[k] for k in keys}
        d = out / "shards/s0"
        assert read(d / "gate.json")["delta"] <= 0.05
        count = 0
        for k in keys:
            assert imgs[k] == {
                f.name: f.read_bytes() for f in (out / "data" / k).iterdir()
            }
            for u, q in tasks[k].items():
                scores = read(d / f"{u}.json")
                assert set(q["selections"]) == set(scores)
                for a, z in scores.items():
                    assert z["times"] == q["selections"][a]
                results[u] = scores
                count += len(scores)
        assert (
            count
            == read(d / "progress.json")["calls"]
            == read(out / "protocol.json")["calls"]
        )
        calls += count
    rows = []
    for u, pairs in details.items():
        r = {
            "uid": u,
            "key": pairs["E30"]["key"],
            "answer": old[u, "E30"]["answer"],
            "active": {},
            "ok": {},
            "credit": {},
            "ties": {},
            "prob": {},
        }
        for p, x in pairs.items():
            assert old[u, p]["key"] == r["key"] and old[u, p]["answer"] == r["answer"]
            arms = refs[u][p].copy()
            r["active"][p] = x["active"]
            for name, offset in [("first", -31), ("second", -27)]:
                changed = name in x["active"]
                arms[name] = results[u][p + "_" + name] if changed else arms["mix"]
                a, b = arms["mix"]["times"], arms[name]["times"]
                delta = [
                    (int(t) - x["n"], int(v) - x["n"])
                    for t, v in zip(a, b, strict=True)
                    if t != v
                ]
                assert delta == ([(offset, offset + 1)] if changed else [])
            for a, z in arms.items():
                assert z["image_tokens"] == 1344 and len(z["times"]) == 16
                tag = p + "_" + a
                sc = evidence(z["raw"], r["answer"])
                r["ok"][tag] = sc["accuracy"]
                r["ties"][tag] = tied(z["raw"])
                for field in ["prob", "credit"]:
                    r[field][tag] = sc[field]
            assert (
                r["ok"][p + "_mix"] == old[u, p]["ok"]["mix"]
                and r["ok"][p + "_global"] == old[u, p]["ok"]["W32"]
            )
        rows.append(r)
    assert len(rows) == 275 and calls == 965
    result = {
        "complete": True,
        "calls": calls,
        "at": reader.now(),
        "correct": {a: sum(r["ok"][a] for r in rows) for a in rows[0]["ok"]},
        "phases": {p: group(rows, p) for p in PHASES},
        "interaction": stats(
            rows, {"E30_second": 1, "E30_first": -1, "L600_second": -1, "L600_first": 1}
        ),
        "rows": rows,
    }
    write(root / "report.json", result)
    print(result["correct"], result["phases"]["E30"]["difference"]["ok"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    if a.watch:
        watch(a.out.resolve(), report, "混合读取中的单帧偏移")
    else:
        report(a.out.resolve())
