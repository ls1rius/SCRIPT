"""Counterfactual guard only against empty slots, or only against current overflow."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.replay_prefix_credits import DESIGN, read, reader, write
from script_core.nested_memory import rank
from script_core.prefix_credits import DIM, LIMIT, SMALL, N
from script_core.quality_codec import EXTRA, HEADER, LENGTH, LOW, STRIDE


def check(sizes, reserve):
    records = {}
    for i, mid, high in sizes:
        if len(records) == N:
            drop = max(records, key=rank)
            assert rank(i) < rank(drop)
            del records[drop]
        free = LIMIT - 4 - sum(records.values())
        if reserve:
            free -= (N - 1 - len(records)) * SMALL
        if free < mid:
            return {"at": i, "shortfall": mid - free}
        records[i] = high if high <= free else mid
    return None


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    src = (ROOT / read(root / "design.json")["source"]).resolve()
    rows = {}
    for k, ref in read(root / "replay.json")["records"].items():
        f = src / "options" / (k + ".dat")
        row = read(f.with_suffix(".json"))
        assert reader.sha(f) == row["sha"]
        sizes = []
        with f.open("rb") as stream:
            for i in row["ids"]:
                data = stream.read(STRIDE)
                stamp, n = HEADER.unpack_from(data, LOW)
                assert stamp // 1000 == i
                m = LENGTH.unpack_from(data, STRIDE - EXTRA)[0]
                sizes.append((i, n + 8 + DIM, m + 8 + DIM))
        assert check(sizes, False) == ref["first_failure"]
        result = check(sizes, True)
        assert result is None or result["at"] >= N
        rows[k] = result
    failures = [r for r in rows.values() if r]
    result = {
        "n": len(rows),
        "failures": len(failures),
        "quantiles": {
            x: np.percentile([r[x] for r in failures], [0, 25, 50, 75, 100]).tolist()
            for x in ["at", "shortfall"]
        }
        if failures
        else {},
    }
    print(result)
    write(
        root / "fill_control.json",
        {"at": reader.now(), "complete": True, **result, "records": rows},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
