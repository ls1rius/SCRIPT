"""Reconstruct every exchange and decode all newly requested sealed images."""

from pathlib import Path
from collections import Counter
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_interval_swap import packets, frame, reader, read, write, inputs


def run(root):
    d = root / "7b"
    reader.clean.verify(d)
    jobs, banks, candidates, ref = inputs(root)
    assert jobs == read(d / "queries.json") and candidates == read(
        d / "candidates.json"
    )
    assert ref == read(d / "reference.json")
    iv = {
        r["uid"]: r["interval"]
        for r in read(
            ROOT / "workdirs/online-cell-capacity-20261213-r1/locations.json"
        )["rows"]
    }
    count = 0
    for k, group in jobs.items():
        path = d / "banks" / k
        assert path.resolve() == banks[k].resolve()
        n, times, images = packets(path)
        images = dict(zip(times, images, strict=True))
        assert len(images) == n
        for q in group.values():
            for seq in q["views"].values():
                assert len(seq) == 16 and sorted(set(seq)) == seq
                for t in seq:
                    assert frame(images[t]).size == (336, 196)
                count += 1
    for u, v in candidates.items():
        lo, hi = iv[u]
        h, m, d0, r = [set(v["views"][a]) for a in "HMDR"]
        y = {t for t in h if lo <= t < hi}
        assert y == r - m == h - d0 and len(y) == v["n"] > 0
        assert not any(lo <= t < hi for t in m | d0)
        assert d0 - h == m - r and len(m - r) == len(y)
        ranked = sorted((min(abs(s - t) for s in y), t) for t in m - h)
        assert {t for _, t in ranked[: len(y)]} == m - r
        for a, (s, b) in v["aliases"].items():
            if s == "new":
                assert jobs[v["bank"]][u]["views"][b] == v["views"][a]
    info = dict(
        questions=len(candidates),
        new_excluding_gate=count - 1,
        by_store=Counter(v["store"] for v in candidates.values()),
        targets=Counter(v["n"] for v in candidates.values()),
        frozen=reader.sha(d / "frozen_hashes.json"),
    )
    print(info)
    write(root / "audit.json", info)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
