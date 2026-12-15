"""Check deterministic ranking restrictions and count why selected images disappear."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_prefix_delay import read, reader, write
from script_core.delay_protocol import profile


def classify(record):
    early = record["E30"]
    late = record["L600"]
    subset = record["S600"]
    p, q, r = [set(x["pool"]) for x in (early, late, subset)]
    a, b, c = [set(x["chosen"]) for x in (early, late, subset)]
    if not (
        r == p & q and a <= p and b <= q and c <= r and len(a) == len(b) == len(c) == 16
    ):
        raise ValueError("invalid pool")
    if not a & r <= c or not b & r <= c:
        raise ValueError("top choices fail restriction consistency")
    dropped = a - q
    displaced = (a & q) - b
    common = a & b
    assert len(dropped) + len(displaced) + len(common) == 16
    assert a - c == dropped and b - c == b - p
    return {
        "evicted": len(dropped),
        "displaced": len(displaced),
        "common": len(common),
        "new": len(b - p),
        "survivors": len(r),
    }


def audit(root):
    src = root / "gpu"
    reader.clean.verify(src)
    report = read(src / "report.json")
    assert report["complete"]
    rows = {}
    for k in read(src / "cases.json"):
        data = read(src / "shards/s0" / (k + ".json"))
        for u, item in data["cases"].items():
            rows[u] = classify(item)
    assert len(rows) == profile(root).eligible and set(rows) == set(report["rows"])
    total = {a: sum(r[a] for r in rows.values()) for a in next(iter(rows.values()))}
    hits = report["rows"]
    for v in hits.values():
        assert not (v["L600"][1] and not v["S600"][1])
    total.update(
        unchanged=sum(v["common"] == 16 for v in rows.values()),
        early_lost=sum(v["E30"][1] and not v["L600"][1] for v in hits.values()),
        late_gained=sum(v["L600"][1] and not v["E30"][1] for v in hits.values()),
        selected_eviction_only=sum(
            v["evicted"] > 0 and v["displaced"] == 0 for v in rows.values()
        ),
    )
    write(root / "ranking.json", {"at": reader.now(), "total": total, "rows": rows})
    print(total)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    audit(p.parse_args().out.resolve())
