"""Cross-check actual packets against independently recomputed lossless footprints."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_lossless_prefix import DESIGN, read, reader, write
from script.audit_twin_pool import DESIGN as PACK
from script_core.twin_pool import BUDGET


def run(folder, pool):
    s = read(folder / "report.json")
    p = read(pool / "report.json")
    assert (
        s["complete"]
        and p["complete"]
        and s["design"] == DESIGN
        and p["design"] == PACK
    )
    assert (
        reader.sha(folder / "design.json") == DESIGN
        and reader.sha(pool / "design.json") == PACK
    )
    assert len(s["rows"]) == 700 and s["rows"].keys() == p["rows"].keys()
    n = 0
    for u, r in s["rows"].items():
        a = p["rows"][u]
        assert r["n"] == a["n"] and len(r["sizes"]) == a["admitted"]
        assert a["largest_png"] == max(z[0] for z in r["sizes"].values())
        for k in ("fixed", "pooled"):
            ref = r["fallback"][k]
            assert all(v == a[k][name] for name, v in ref.items()), (u, k)
            assert (r["need"]["plain"][k] <= BUDGET) == (not a[k]["downgraded"])
            n += len(ref["codes"])
        for t in r["need"].values():
            assert t["fixed"] >= t["pooled"] >= t["final"]
            assert r["need"]["either"]["pooled"] <= t["pooled"]
    result = {
        "complete": True,
        "at": reader.now(),
        "packets": n,
        "branches": len(p["rows"]),
        "admitted": sum(r["admitted"] for r in p["rows"].values()),
        "storage_report": reader.sha(pool / "report.json"),
        "size_report": reader.sha(folder / "report.json"),
    }
    write(folder / "checked.json", result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pool", type=Path, required=True)
    a = p.parse_args()
    run(a.out, a.pool)
