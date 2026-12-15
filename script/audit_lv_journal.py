"""Independent state reconstruction from raw keys. No questions required."""

import sys, struct
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_journal import paths, read, reader, write, Journal, SIZE, IMAGES, CAP
from script_core.lv_journal import CUTS


def check(root, src, k):
    v = read(root / "verified" / (k + ".json"))
    f = root / "states" / k
    assert reader.sha(f) == v["sha"] and f.stat().st_size == SIZE
    buf = f.read_bytes()
    assert buf[-IMAGES:] == (src / "states" / (k + ".U")).read_bytes()
    state = Journal.restore(buf)
    data = state.records()
    assert (
        0 < len(data) == v["n"] <= CAP and state.header[1].rstrip(b"\0").decode() == k
    )
    feat = src / "gpu/shards/s0" / (k + ".npz")
    assert reader.sha(feat) == v["input"]
    with np.load(feat) as z:
        x, ts = z["keys"], z["ts"]
    assert np.array_equal(data["ms"], ts)
    dist = np.r_[0, np.count_nonzero((x[1:] >= 0) != (x[:-1] >= 0), axis=1)]
    assert np.array_equal(dist, data["delta"])
    book = (root / "codebook.bin").read_bytes()
    assert buf[140 : 140 + len(book)] == book
    matrix = np.frombuffer(book, np.int8, offset=4096).reshape(64, 768).astype(float)
    scores = x.astype(float) @ matrix.T / np.linalg.norm(matrix, axis=1)
    raw = data["raw"]
    n = len(raw)
    c = Counter(observations=n)
    for j, (a, b) in enumerate(zip(CUTS, CUTS[1:])):
        values = scores[:, a:b]
        margin = values.max(axis=1) - values[np.arange(n), raw[:, j]]
        assert margin.max() < 0.0002
        c["near_ties"] += int(sum(margin > 1e-9))
    reset = np.r_[True, np.any(raw[1:, :2] != raw[:-1, :2], axis=1)] | (dist > 192)
    assert np.array_equal(reset, data["reset"])
    c["episodes"] = int(sum(reset))
    expected = np.zeros_like(raw)
    checks = {0, n // 2, n - 1}
    changes = []
    live = np.zeros(n, dtype=bool)
    for j in range(152):
        live[state.images.info(j)[0]] = True
    assert int(live.sum()) == 152
    distinct = np.zeros(n, dtype=bool)
    for j in range(5):
        confirmed = np.r_[False, raw[1:, j] == raw[:-1, j]] & ~reset
        source = np.maximum.accumulate(np.where(confirmed | reset, np.arange(n), 0))
        expected[:, j] = np.where(reset[source], 0, raw[source, j])
        old = np.r_[0, expected[:-1, j]]
        value = expected[:, j]
        conflict = (old != 0) & (value != 0) & (value != old)
        invalid = (old != 0) & (value == 0)
        c["conflicts"] += int(conflict.sum())
        c["null_invalidations"] += int((invalid & ~reset).sum())
        c["reset_invalidations"] += int((invalid & reset).sum())
        c["first_confirmed"] += int(((old == 0) & (value != 0)).sum())
        c["repeats"] += int((confirmed & (old == value) & (value != 0)).sum())
        c["held_across_one"] += int(((value != 0) & (raw[:, j] != value)).sum())
        supports = confirmed & (value != 0)
        distinct[supports] = True
        distinct[:-1] |= supports[1:]
        version = np.cumsum((value != 0) & (old != value))
        observed = np.flatnonzero(supports)
        assert version.max() == len(set(version[observed]))
        present = live[observed] | live[observed - 1]
        c["versions"] += int(version.max())
        c["versions_linked"] += len(set(version[observed[present]]))
        for i in np.flatnonzero(conflict | invalid):
            changes.append((int(i), j))
            checks.update((int(i), int(i - 1)))
    assert np.array_equal(expected, data["state"])
    fields = state.words()
    cache = {}
    for i in sorted(checks):
        snap = state.snapshot(i)
        assert (
            snap["ordinal"] == i
            and snap["ms"] == ts[i]
            and snap["episode_start"] == np.flatnonzero(reset[: i + 1])[-1]
        )
        cache[i] = snap
        for j, (key, labels) in enumerate(fields.items()):
            rec = snap["fields"][key]
            val = expected[i, j]
            assert rec["inferred"] == (labels[val] if val else None)
            if val:
                a, b = rec["supports"]
                assert (
                    b == a + 1
                    and b <= i
                    and raw[a, j] == raw[b, j] == val
                    and not reset[b]
                )
                assert a >= snap["episode_start"]
                c["supports"] += 2
                c["expired_supports"] += rec["images"].count(False)
    for i, j in changes:
        key = list(fields)[j]
        assert cache[i - 1]["fields"][key]["invalidated_at"] == i
    c["distinct_supports"] = int(distinct.sum())
    c["distinct_live"] = int((distinct & live).sum())
    c["snapshots"] = len(checks)
    return c


def run(root, partial=False):
    src = paths(root)
    keys = sorted(p.stem for p in (root / "verified").glob("*.json"))
    assert keys and (partial or len(keys) == 83)
    counts = Counter()
    for k in keys:
        counts.update(check(root, src, k))
    print(len(keys), counts, flush=True)
    if not partial:
        assert counts["observations"] == 340416
        write(
            root / "state_audit.json",
            dict(at=reader.now(), videos=len(keys), totals=dict(counts)),
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2:] == ["partial"])
