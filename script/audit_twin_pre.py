"""Recompute block selections using unpacked bit arrays and interval searches."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_twin_ledger import metadata, read, write, reader, Ledger
from script.check_twin_pre import positions


def audit(root):
    src = root / "gpu/shards/s0"
    hashes = read(src / "hashes.json")
    ref = {r["uid"]: r for r in read(root / "pre.json")["rows"]}
    rows = []
    for uid, q in metadata(root).items():
        checks = {}
        for b in "AB":
            k = uid + "_" + b
            p = src / (k + ".bin")
            assert reader.sha(p) == hashes[k]
            s = Ledger(p.read_bytes())
            codes = [s.at(i)[4] for i in range(s.n)]
            keys = [int.from_bytes(c, "big") for c in codes]
            bits = np.unpackbits(
                np.frombuffer(b"".join(codes), dtype=np.uint8).reshape(s.n, -1), axis=1
            )
            times = np.array([s.at(i)[1] for i in range(s.n)])
            for n in ((s.n + 1) // 2, s.n):
                delta = np.count_nonzero(bits[: n - 1] != bits[1:n], axis=1)
                end = n // 4 * 4
                before = np.r_[0, delta][:end].reshape(-1, 4)
                after = np.r_[delta, 0][:end].reshape(-1, 4)
                offsets = dict(
                    outgoing=after.argmax(1),
                    incoming=before.argmax(1),
                    previous=(before.argmax(1) - 1) % 4,
                    minimum=before.argmin(1),
                )
                idx = {a: np.arange(0, end, 4) + x for a, x in offsets.items()}
                seq = list(positions(keys[:n]))
                for a, v in idx.items():
                    np.testing.assert_array_equal([r[a] for r in seq], v)
            if q["evidence_intervals"]:
                low, high = np.array(q["evidence_intervals"][b]).T
                hits = {}
                for a, v in idx.items():
                    t = times[v]
                    hits[a] = int(
                        np.all(t.searchsorted(low) < t.searchsorted(high, side="right"))
                    )
                    checks[a] = checks.get(a, 0) + hits[a] / 2
                rows.append(dict(uid=k, task=q["task"], hits=hits))
        for a, h in checks.items():
            assert ref[uid]["coverage"][a] == h
    assert len(ref) == 142 and len(rows) == 246
    for task in ("HSR", "EOR"):
        pairs = [
            (x["hits"]["outgoing"], x["hits"]["previous"])
            for x in rows
            if x["task"] == task
        ]
        print(task, len(pairs), sum(i != j for i, j in pairs))
    write(
        root / "pre_audit.json",
        dict(
            at=reader.now(), hash=reader.sha(root / "pre.json"), branches=284, rows=rows
        ),
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
