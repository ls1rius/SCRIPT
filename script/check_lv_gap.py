"""Cross-check support from intervals between consecutive retained times. Separate storage and ranking effects."""

from pathlib import Path
import sys
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_gap import inputs, reader, read, write, Mini, DESIGN
from script.audit_lv_answers import verify


def main(root):
    mini, dense, _ = inputs(root)
    d = read(root / "report.json")
    assert d["complete"] and d["design"] == DESIGN
    ARMS = tuple(d["stats"])
    summaries = {a: Counter() for a in ARMS}
    gaps = {a: [] for a in ARMS}
    for r in d["checks"]:
        k = r["key"]
        old = Mini.restore((mini / "states" / k).read_bytes())
        obs = old.records()
        raw = obs["raw"][:, 3]
        t = obs["ms"] / 1000
        ends = np.r_[np.flatnonzero(raw[1:] != raw[:-1]) + 1, len(raw)]
        for a, v in r["arms"].items():
            ids = np.array(v["sites"])
            positions = np.searchsorted(ends, ids, side="right")
            lengths = np.minimum(ends[positions], np.r_[ids[1:], len(raw)]) - ids
            assert int(lengths.sum()) == v["timed"]
            assert int(lengths[raw[ids] != 0].sum()) == v["positive_timed"]
            assert len(set(positions)) == v["held"]
            assert len(set(positions[raw[ids] != 0])) == v["positive_held"]
            gaps[a].append(float(np.diff(np.r_[t[0], t[ids], t[-1]]).max()))
            spans = ends - np.r_[0, ends[:-1]]
            summaries[a]["long"] += int(sum(spans[np.unique(positions)] > 4))
            summaries[a]["long_n"] += int(sum(spans > 4))
            summaries[a]["multi"] += v["held"] - v["single"]
    labels = {
        r["uid"]: r["interval"]
        for r in read(ROOT / read(dense / "design.json")["labels"])["rows"]
    }
    groups = {}
    for name, part in [
        ("all", d["rows"]),
        ("short", [r for r in d["rows"] if r["duration"] <= 8]),
        ("long", [r for r in d["rows"] if r["duration"] > 8]),
    ]:
        counts = Counter()
        for r in part:
            lo, hi = labels[r["uid"]]
            for a in ARMS:
                seq = r["times"][a]
                assert (
                    len(set(seq)) == 16
                    and int(any(lo <= t < hi for t in seq)) == r[a] <= r[a + "_stored"]
                )
            tag = str(r["AG_stored"]) + str(r["AW_stored"])
            counts[tag] += 1
            counts[tag + "_AG"] += r["AG"]
            counts[tag + "_AW"] += r["AW"]
        if name != "long":
            for suffix in ("", "_stored"):
                verify(
                    [r["key"] for r in part],
                    np.array([r["AG" + suffix] - r["AW" + suffix] for r in part]),
                    1,
                    d["tests"]["AGAW" + ("hit" if name == "all" else name) + suffix],
                )
        groups[name] = dict(counts)
    med = {a: float(np.median(v)) for a, v in gaps.items()}
    print(med, groups)
    write(
        root / "crosscheck.json",
        dict(
            report=reader.sha(root / "report.json"),
            summary=summaries,
            median_max_gap=med,
            groups=groups,
        ),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
