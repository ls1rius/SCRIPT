"""Verify update counts, membership and the four deterministic phases."""

from pathlib import Path
import sys, struct

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.eviction_action_prototypes import DESIGN, read, write, reader
from script_core.evicted_stream import read_history


def run(root):
    cfg = read(root / "design.json")
    assert reader.sha(root / "design.json") == DESIGN
    hist = ROOT / cfg["history"]
    metrics = read(root / "metrics.json")
    count = 0
    for k, m in metrics.items():
        raw = read_history((hist / "states" / k).read_bytes())
        events = [raw[i : i + 100] for i in range(0, len(raw), 100)]
        assert len(events) == m["evictions"] and m["free"] >= 0
        n, left = divmod(len(events), 4)
        assert m["writes"] == n
        for j, a in enumerate(("P1", "F", "P3", "P4", "A", "I")):
            data = (root / "logs" / (k + "." + a)).read_bytes()
            assert data[0] == left and len(data) == 109 + n * 100 == m["size"]
            assert struct.unpack_from("<I", data, 105)[0] == n
            for u in range(n):
                record = data[109 + 100 * u : 209 + 100 * u]
                group = events[4 * u : 4 * u + 4]
                assert record in group
                if j < 4:
                    assert group[j] == record
                count += 1
            if left:
                assert data[5:105] in events[-left:]
    assert len(metrics) == 83 and count == 6 * 11796
    write(
        root / "checked.json",
        dict(
            at=reader.now(),
            complete=True,
            committed=count,
            policies=6,
            min_remaining=min(m["free"] for m in metrics.values()),
            max_log=max(m["size"] for m in metrics.values()),
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
