"""Secondary replay for a byte-times-duration priority among expiring frames."""

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_recent_defer import verify_case
from script.run_recent_defer import ORIG, freeze, read, reader, work, write

ENTRY = "script/run_recent_area.py"
DESIGN = "2510b25f322b11475c1a183b1eff193a81c083c2d3428a6ad67a02d04806c2f6"


def prepare(out, base, simulation):
    src = base / "gpu-32"
    reader.clean.verify(src)
    assert reader.sha(src / "design.json") == ORIG
    assert read(src / "control/queue_status.json")["state"] == "complete"
    cases = read(src / "cases.json")
    expected = read(simulation / "area.json")["results"]["32"]
    assert set(cases) == set(expected["rows"]) and expected["sum"] == -2524
    out.mkdir()
    (out / "tapes").mkdir()
    for k in cases:
        (out / "tapes" / k).symlink_to((src / "tapes" / k).resolve())
    write(
        out / "protocol.json",
        {
            "at": reader.now(),
            "clip": read(src / "protocol.json")["clip"],
            "reserve": 32,
            "cap": 32,
            "policy": "area",
            "baseline": str(src),
            "simulation": str(simulation),
        },
    )
    write(out / "expected.json", expected["rows"])
    write(out / "cases.json", cases)
    freeze(out, design=DESIGN)


def report(out):
    p = read(out / "protocol.json")
    sim = Path(p["simulation"])
    base = Path(p["baseline"])
    for folder, digest in [(out, DESIGN), (base, ORIG)]:
        reader.clean.verify(folder)
        assert (
            reader.sha(folder / "design.json") == digest
            and read(folder / "control/queue_status.json")["state"] == "complete"
        )
    cases = read(out / "cases.json")
    assert cases == read(base / "cases.json")
    expected = read(out / "expected.json")
    original = read(sim / "caps.json")["results"]["32"]["rows"]
    records = {}
    for k, c in cases.items():
        assert (out / "tapes" / k).samefile(base / "tapes" / k)
        rec = verify_case(
            base, out, k, c, expected[k], original[k]["immediate_192"], 32, 32
        )
        rec["other_inputs"] = original[k]["longest_32"]["totals"]["inputs"]
        records[k] = rec
    total = sum((Counter(v) for v in records.values()), Counter())
    assert (
        total["other_inputs"] - total["inputs"] == 2524
        and total["reads"] == 222
        and total["states"] == 232
    )
    obj = {
        "at": reader.now(),
        "complete": True,
        "exact": True,
        "totals": dict(total),
        "peak": max(v["peak"] for v in expected.values()),
        "max_query": max(max(v["query_batches"]) for v in expected.values()),
        "records": records,
    }
    write(out / "report.json", obj)
    print(total)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=Path)
    p.add_argument("--simulation", type=Path)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root, a.base.resolve(), a.simulation.resolve())
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 5120
        reader.supervise(root, list(a.gpu))
    elif a.cmd == "work":
        work(root)
    else:
        report(root)
