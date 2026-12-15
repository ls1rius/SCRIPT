"""A worst-case three-packet space test on each archived endpoint."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_online_pilot import read, reader, write
from script_core.pooled_key8 import (
    BASE,
    COUNT,
    DIM,
    HEADER,
    LIMIT,
    ROOM,
    SLOT,
    SMALL,
    Key8,
    PooledKey8,
    spread,
)


def audit(src):
    reader.clean.verify(src)
    folder = src / "shards/s0"
    items = read(folder / "builds.json")
    results = {}
    sizes = []
    for k, item in items.items():
        f = folder / (k + ".key8")
        assert reader.sha(f) == item["sha"]
        anchor = Key8.restore(f.read_bytes())
        x = PooledKey8()
        x.n = anchor.n
        lengths = []
        for i, site in enumerate(spread(x.n, COUNT)):
            pos = 4 + i * SMALL
            _, n = HEADER.unpack_from(anchor.storage, pos)
            frame = anchor.storage[pos : pos + 8 + n]
            key = anchor.storage[pos + ROOM : pos + SMALL]
            assert len(key) == DIM
            x.entries[site] = bytes(frame + key)
            lengths.append(len(frame) + DIM)
        persisted = x.dump()
        assert PooledKey8.restore(persisted).canonical().storage == anchor.storage
        sizes.extend(lengths)
        # Replace the three smallest complete slots to maximize the resulting size.
        worst = BASE + sum(sorted(lengths)[3:]) + 3 * SLOT
        spare = LIMIT - len(persisted)
        assert spare == LIMIT - BASE - sum(lengths)
        results[k] = {
            "size": len(persisted),
            "spare": spare,
            "worst_three": worst,
            "guaranteed": worst <= LIMIT,
        }
    assert len(results) == 83 and len(sizes) == 15936
    bound = BASE + (COUNT - 3) * SMALL + 3 * SLOT - LIMIT
    stats = {
        "required_saving": bound,
        "pass": sum(o["guaranteed"] for o in results.values()),
        "mean_slot": float(np.mean(sizes)),
    }
    for f in ("size", "spare", "worst_three"):
        stats[f] = np.quantile([v[f] for v in results.values()], [0, 0.5, 1]).tolist()
    return {"at": reader.now(), "summary": stats, "rows": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    data = audit(a.source.resolve())
    write(a.out, data)
    print(data["summary"])
