"""Test key retention against pixel-only uses of the same cache."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_key8 import ARMS, DESIGN, build, read, reader, write
from script.report_equal_bytes import collect
from script.report_reference_mask import contrast


def gather(root):
    src = root / "gpu"
    reader.clean.verify(src)
    assert reader.sha(root / "design.json") == DESIGN
    cost = read(src / "report.json")
    assert cost["complete"]
    original = Path(read(src / "protocol.json")["source"])
    anchors = {r["uid"]: r for r in collect(original)[0]}
    seen = set()
    rows = []
    for j in range(3):
        part = root / f"part-{j}"
        old = original / part.name
        reader.clean.verify(part)
        assert reader.sha(part / "design.json") == DESIGN
        qs, gate = build(src, old)
        assert qs == read(part / "queries.json") and gate == read(part / "gate.json")
        gold = read(old / "evaluation.json")
        archived = read(old / "archived.json")
        folder = part / "shards/s0"
        assert read(folder / "gate.json")["delta"] <= 0.05
        assert read(folder / "progress.json")["completed"] == len(gold)
        for key, items in qs.items():
            assert key not in seen
            seen.add(key)
            for uid, q in items.items():
                answer = gold[uid]["answer"]
                bounds = gold[uid]["bounds"]
                results = read(folder / (uid + ".json"))
                assert list(results) == list(ARMS)
                for a in ARMS:
                    assert results[a]["times"] == q["selections"][a]
                results["scan5461"] = read(old / "shards/s0" / (uid + ".json"))[
                    "compact"
                ]
                results.update(archived[uid])
                row = {
                    "key": key,
                    "uid": uid,
                    "ok": {},
                    "pred": {},
                    "hit": {},
                    "shared": {},
                }
                for arm, x in results.items():
                    assert (
                        x["image_tokens"] == 1344
                        and len(x["raw"]) == 4
                        and np.isfinite(x["raw"]).all()
                    )
                    prediction = "ABCD"[np.argmax(x["raw"])]
                    if arm not in ARMS:
                        alias = "compact" if arm == "scan5461" else arm
                        assert prediction == anchors[uid]["pred"][alias]
                    row["pred"][arm] = prediction
                    row["ok"][arm] = prediction == answer
                    if bounds and 1 <= bounds[1] - bounds[0] <= 60:
                        row["hit"][arm] = any(
                            bounds[0] <= t < bounds[1] for t in x["times"]
                        )
                    row["shared"][arm] = len(
                        set(results["key8"]["times"]) & set(x["times"])
                    )
                rows.append(row)
    assert len({r["uid"] for r in rows}) == len(rows) == 1274 and len(seen) == 83
    assert sum(bool(r["hit"]) for r in rows) == 900
    return rows, cost


def report(root):
    rows, cost = gather(root)
    metrics = {}
    for arm in rows[0]["ok"]:
        metrics[arm] = {
            "correct": sum(r["ok"][arm] for r in rows),
            "short_hits": sum(r["hit"].get(arm, False) for r in rows),
            "shared_with_keys": float(np.mean([r["shared"][arm] for r in rows])),
            "identical_with_keys": sum(r["shared"][arm] == 16 for r in rows),
        }
    assert metrics["rescan4693"]["identical_with_keys"] == cost["same"]
    comparisons = {}
    for arm, baseline, threshold in [
        ("key8", "scan5461", -3),
        ("key8", "rescan4693", 0),
        ("key8", "k64", None),
        ("key8", "k192", None),
        ("rescan4693", "scan5461", None),
    ]:
        c = contrast(rows, {arm: 1, baseline: -1}, threshold is not None)
        c["changed"] = sum(r["pred"][arm] != r["pred"][baseline] for r in rows)
        if threshold is not None:
            c.update(threshold_pp=threshold, supported=bool(c["ci_pp"][0] > threshold))
        comparisons[arm + "_vs_" + baseline] = c
    result = {
        "at": reader.now(),
        "complete": True,
        "metrics": metrics,
        "cost": cost,
        "comparisons": comparisons,
    }
    print(result)
    write(root / "report.json", dict(result, rows=rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    report(p.parse_args().out.resolve())
