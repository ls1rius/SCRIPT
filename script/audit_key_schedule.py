"""Study admission and indexing counts conditional on spare key space, by real horizon."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from script.run_online_pilot import read, write
from script_core.key_schedule import arrivals, simulate
from script_core.long_memory import CAPACITY, COUNT
from script_core.sealed_index import BLOCK


def run(series, out):
    n = {
        f.parent.name: read(f)["samples"]
        for f in sorted((series / "states").glob("*/metadata.json"))
    }
    assert len(n) == 103
    events = list(arrivals(max(n.values()), COUNT))
    at = np.searchsorted([t for t, _ in events], list(n.values()), side="right") - 1
    counts = {
        "accepted": int((at + 1).sum()),
        "arrivals": sum(n.values()),
        "horizons": n,
        "rows": [],
    }
    for batch in [1, 16]:
        for limit in ([0] if batch == 1 else []) + [15, 31, 47, 63, 95, 127, 159, 175]:
            peak = COUNT - limit - 1 + batch
            row = {
                "batch": batch,
                "limit": limit,
                "max_keys": peak,
                "sufficient_packet_size": (CAPACITY - 4 - BLOCK * peak) // COUNT - 5,
                "policies": {},
            }
            for p in ["durable", "old", "recent", "fragile"]:
                x = np.array(list(simulate(events, COUNT, limit, batch, p)), int)
                _, total, missing, _ = x[at].T
                extra = ((missing + 15) // 16) * 16
                t = x[:, 0]
                # An independent stress probe every 300 arrivals, plus each final prefix and 192.
                all_probe = 0
                probes = 0
                for h in n.values():
                    steps = np.unique([COUNT, *range(300, h + 1, 300), h])
                    m = x[np.searchsorted(t, steps, side="right") - 1, 2]
                    all_probe += int((((m + 15) // 16) * 16).sum())
                    probes += len(steps)
                row["policies"][p] = {
                    "write": int(total.sum()),
                    "mean_write": float(total.mean()),
                    "max_unindexed": int(x[:, 2].max()),
                    "end_only_query": int(extra.sum()),
                    "probe_300s_cost": all_probe,
                    "probes": probes,
                    "total_with_probes": int(total.sum()) + all_probe,
                    "by_video": total.tolist(),
                }
            assert all(
                np.all(
                    np.array(row["policies"]["durable"]["by_video"]) <= v["by_video"]
                )
                for v in row["policies"].values()
            )
            counts["rows"].append(row)
            print(
                batch,
                limit,
                row["sufficient_packet_size"],
                [
                    (v["write"], v["total_with_probes"])
                    for v in row["policies"].values()
                ],
            )
    print(counts["accepted"], counts["arrivals"], probes)
    write(out / "costs.json", counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("series", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.series, a.out)
