"""Re-evaluate only tie decisions with unrounded last-layer arithmetic."""

from pathlib import Path

import numpy as np

from script.report_reference_mask import contrast
from script.run_equal_ties import (
    ARMS,
    DESIGN,
    assemble,
    choose,
    enumerate_rules,
    read,
    reader,
    tied,
    write,
)


def report(out):
    out = Path(out)
    reader.clean.verify(out)
    assert reader.sha(out / "design.json") == DESIGN
    old = Path(read(out / "protocol.json")["source"])
    cases, rows, _ = assemble(old)
    assert cases == read(out / "cases.json")
    priorities = enumerate_rules(rows)
    assert priorities == read(out.parent / "rules.json")
    folder = out / "shards/s0"
    assert read(folder / "progress.json")["completed"] == 381
    checks = []
    counts = {k: 0 for k in ARMS}
    for r in rows.values():
        r["ok"] = {k: "ABCD"[min(t)] == r["answer"] for k, t in r["targets"].items()}
    for group in cases.values():
        for item in group:
            uid, k = item["uid"], item["arm"]
            r = rows[uid]
            y = read(folder / (uid + "." + k + ".json"))
            assert (
                y["delta"] <= 0.05
                and tied(y["original"]) == tied(y["raw"]) == r["targets"][k]
            )
            np.testing.assert_allclose(y["raw"], item["raw"], rtol=0, atol=0.05)
            idx = choose(y["raw"], y["projected"])
            assert idx in r["targets"][k]
            counts[k] += idx != min(r["targets"][k])
            r["ok"][k] = "ABCD"[idx] == r["answer"]
            checks.append(y)
    total = {k: sum(r["ok"][k] for r in rows.values()) for k in ARMS}
    results = {}
    for other in ARMS[1:]:
        c = contrast(
            list(rows.values()), {"compact": 1, other: -1}, other != "original_pixels"
        )
        d = [x["compact"] - x[other] for x in priorities.values()]
        c.update(min_net=min(d), max_net=max(d), positive_rules=sum(z > 0 for z in d))
        if other != "original_pixels":
            c["passes_sensitivity"] = c["ci_pp"][0] > (-3 if other == "k192" else 0)
        results[other] = c
    data = {
        "at": reader.now(),
        "complete": True,
        "rows_replayed": len(checks),
        "max_delta": max(x["delta"] for x in checks),
        "roundtrip_errors": sum(x["original"] != x["roundtrip"] for x in checks),
        "projection_ties": sum(len(tied(x["projected"])) > 1 for x in checks),
        "changed": counts,
        "correct": total,
        "comparisons": results,
    }
    write(out / "report.json", data)
    print(data)
