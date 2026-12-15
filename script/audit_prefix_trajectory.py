"""Verify dense/sparse endpoint identities and decompose intermediate access changes."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_prefix_delay import inputs, spread, top16
from script.run_prefix_trajectory import (
    DESIGN,
    HEADER,
    LIMIT,
    read,
    reader,
    tape,
    write,
)
from script_core.prefix_trajectory import aggregate, trace


def run(out, probe):
    reader.clean.verify(out)
    reader.clean.verify(probe)
    assert reader.sha(out / "design.json") == DESIGN
    src = Path(read(out / "protocol.json")["src"])
    assert (
        read(probe / "audit.json")["complete"]
        and Path(read(probe / "protocol.json")["src"]) == src
    )
    p = read(src / "protocol.json")
    cases, gold, _ = inputs(Path(p["base"]), Path(p["source"]))
    results = {}
    hashes_checked = peak = 0
    folder = out / "shards/s0"
    for key, c in cases.items():
        meta = read(folder / (key + ".json"))
        peak = max(peak, meta["peak"])
        assert meta["hashes"] == {
            f.name: reader.sha(f) for f in (folder / key).iterdir()
        }
        ref = probe / "shards/s0"
        record = read(ref / (key + ".json"))
        assert record["hashes"] == {
            f.name: reader.sha(f) for f in (ref / key).iterdir()
        }
        change = {}
        with (out / "tapes" / key).open("rb") as f:
            for i, v in enumerate(tape(f)):
                if v is not None:
                    change[i + 1] = HEADER.unpack_from(v)[0]
                    assert change[i + 1] // 1000 == i
        ends = {s + d for s in c["early"].values() for d in (0, 570)}
        assert set(map(int, meta["states"])) == ends
        for n, h in meta["states"].items():
            assert h == record["hashes"][n + ".bin"]
            hashes_checked += 1
        grid = {}
        for uid, start in c["early"].items():
            with np.load(folder / key / f"{uid}.npz", allow_pickle=False) as f:
                counts, stamps, scores = f["counts"], f["stamps"], f["scores"]
            stop = start + 570
            expected = sorted(n for n in ends | set(change) if start <= n <= stop)
            assert counts.tolist() == expected
            for n, st in zip(expected, stamps):
                if n not in grid:
                    grid[n] = [change[j + 1] for j in spread(n, 192)]
                assert st.tolist() == grid[n]
            for j, a in [(0, "E30"), (-1, "L600")]:
                sel = top16((stamps[j] / 1000).tolist(), scores[j], range(192))
                assert sel == record["rows"][uid][a]["chosen"]["solo"]
                assert np.array_equal(
                    scores[j],
                    np.load(ref / key / f"{uid}-{a}.npy", allow_pickle=False)[0],
                )
            # Verify score invariance also at interior states when slots move.
            seen = {}
            for stamp, s in zip(stamps, scores):
                for t, v in zip(stamp, s):
                    assert seen.setdefault(t, v) == v
            r = trace(counts, stamps, scores, gold[uid]["bounds"], stop)
            results[uid] = {"video": key, **r}
    rows = list(results.values())
    assert set(gold) == set(results) and peak <= LIMIT
    total = {
        f: sum(r[f] for r in rows)
        for f in ("stored_steps", "observations", "stored_start", "stored_end")
    }
    total.update(
        states_checked=hashes_checked, peak=peak, n=len(rows), steps=571 * len(rows)
    )
    stats = {str(k): aggregate(rows, k) for k in (8, 16, 32, 64)}
    print(total, stats["16"])
    write(
        out / "trajectory.json",
        {
            "at": reader.now(),
            "complete": True,
            "total": total,
            "stats": stats,
            "rows": results,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--probe", required=True, type=Path)
    a = p.parse_args()
    run(a.out.resolve(), a.probe.resolve())
