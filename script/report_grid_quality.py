"""Verify the four matched QA arms and estimate the density by fidelity interaction."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_grid_quality import DESIGN, Wide, read, reader, write
from script.report_double_grid import contrast, inputs


def report(root):
    assert reader.sha(root / "design.json") == DESIGN
    src = (ROOT / read(root / "design.json")["source"]).resolve()
    records = inputs(src)
    parts = {p for _, p, _ in records.values()}
    labels = {
        u: g
        for part in parts
        for u, g in read(
            Path(read(part / "protocol.json")["old"]) / "evaluation.json"
        ).items()
    }
    ref = read(src / "report.json")
    loc = {r["uid"]: r["ok"] for r in read(src / "localization.json")["rows"]}
    rows = {r["uid"]: r for r in ref["rows"]}
    hashes = read(root / "hashes.json")
    deltas = []
    seen = set()
    for d in sorted(root.glob("qa-*")):
        reader.clean.verify(d)
        assert read(d / "control/queue_status.json")["state"] == "complete"
        f = d / "shards/s0"
        deltas.append(read(f / "gate.json")["delta"])
        low = src / d.name / "shards/s0"
        for k, qs in read(d / "queries.json").items():
            _, part, orig = records[k]
            path = d / "banks" / k
            assert reader.sha(path) == hashes[k]
            stamps = set(Wide.restore(path.read_bytes()).times())
            for u, q in qs.items():
                assert u not in seen and q["prompt"] == orig[u]["prompt"]
                seen.add(u)
                r = rows[u]
                assert r["key"] == k == labels[u]["video"]
                z = read(f / (u + ".json"))
                z.update(read(low / (u + ".json")))
                z["base"] = read(part / "shards/s0" / (u + ".json"))["key8"]
                assert (
                    z["high384"]["times"]
                    == z["low384"]["times"]
                    == q["selections"]["high384"]
                )
                assert z["low192"]["times"] == z["base"]["times"]
                for a, x in z.items():
                    assert len(x["times"]) == 16 and set(x["times"]) <= stamps
                    assert (
                        x["image_tokens"] == 1344
                        and len(x["raw"]) == 4
                        and np.isfinite(x["raw"]).all()
                    )
                    p = "ABCD"[max(range(4), key=x["raw"].__getitem__)]
                    ok = int(p == labels[u]["answer"])
                    if a == "high384":
                        r["pred"][a] = p
                        r["ok"][a] = ok
                    else:
                        assert r["pred"][a] == p and r["ok"][a] == ok
    assert (
        len(deltas) == 4
        and max(deltas) <= 0.05
        and seen == set(rows)
        and len(rows) == 1096
    )
    result = {
        "at": reader.now(),
        "complete": True,
        "gates": deltas,
        "rows": list(rows.values()),
    }
    groups = {
        "all": list(rows.values()),
        "short": [r for r in rows.values() if r["short"]],
    }
    for name, a, b in [
        ("gained", 0, 1),
        ("lost", 1, 0),
        ("kept", 1, 1),
        ("miss", 0, 0),
    ]:
        groups[name] = [
            rows[u] for u, g in loc.items() if g["read192"] == a and g["read384"] == b
        ]
    for tag, subset in groups.items():
        res = {
            "n": len(subset),
            "counts": {
                a: sum(int(r["ok"][a]) for r in subset)
                for a in ("base", "low192", "low384", "high384")
            },
        }
        if tag in ("all", "short"):
            for name, weights in [
                ("high_density", {"high384": 1, "base": -1}),
                ("quality", {"high384": 1, "low384": -1}),
                ("interaction", {"high384": 1, "base": -1, "low384": -1, "low192": 1}),
            ]:
                res[name] = contrast(subset, weights)
        result[tag] = res
        print(tag, res)
    assert result["all"]["counts"]["base"] == ref["all"]["totals"]["base"]
    write(root / "report.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    report(p.parse_args().out.resolve())
