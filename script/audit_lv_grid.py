"""Independent chronological-subset reconstruction for every rotated 152-of-384 mask."""

from pathlib import Path
from collections import Counter
import sys, numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_path import read, reader, write, inputs, packets, full_packets
from script.run_lv_mini_qa import mini_inputs
from script_core.lv_mini import ROOM


def audit(root):
    cfg, (small, large) = inputs(root)
    m = ROOT / read(small / "design.json")["mini"]
    _, dense, _ = mini_inputs(m)
    base = ROOT / read(dense / "design.json")["source"]
    labels = {
        r["uid"]: r["interval"]
        for r in read(ROOT / cfg["labels"])["rows"]
        if not r["clock"] and r["interval"] is not None
    }
    data = read(root / "grid.json")
    assert data["complete"] and data["design"] == reader.sha(root / "grid_design.json")
    rows = {r["uid"]: r for r in data["rows"]}
    assert rows.keys() == labels.keys()
    counts = {a: Counter() for a in ["all", "short", "long"]}
    checked = 0
    for k in sorted(set(r["key"] for r in rows.values())):
        path = small / "banks" / ("mini_" + k)
        _, ts, entries = packets(path)
        _, ss, _ = full_packets(large / "banks" / ("journal_" + k))
        order = np.argsort(ts)
        times = np.array(ts)[order]
        anchor = np.array([np.searchsorted(times, t) for t in ss])
        assert len(set(anchor)) == 152 and set(times[anchor]) == set(ss)
        subsets = np.sort((anchor[None, :] + np.arange(384)[:, None]) % 384, axis=1)
        buf = path.read_bytes()
        keys = np.array(
            [np.frombuffer(buf, np.int8, 768, entries[j][1] - 8 + ROOM) for j in order],
            np.float32,
        )
        keys /= np.sqrt((keys * keys).sum(1, keepdims=True))
        with np.load(base / "gpu/shards/s0" / (k + ".npz")) as z:
            ids = z["uids"].tolist()
            matrix = z["text"] @ keys.T
        for uid, score in zip(ids, matrix, strict=True):
            if uid not in rows:
                continue
            row = rows[uid]
            lo, hi = labels[uid]
            positive = (times >= lo) & (times < hi)
            hits = positive[subsets]
            possible = hits.any(1)
            # Find the first positive by score, then count higher-ranked negatives.
            s = score[subsets]
            idx = np.where(hits, s, -np.inf).argmax(1)
            best = s[np.arange(len(idx)), idx]
            preceding = (s > best[:, None]) | (
                (s == best[:, None]) & (np.arange(152) < idx[:, None])
            )
            found = possible & (preceding.sum(1) < 16)
            assert (
                possible.tolist() == row["rotstored"]
                and found.tolist() == row["rothit"]
            )
            if positive.any():
                i = np.where(positive, score, -np.inf).argmax()
                assert row["rank"] == 1 + int(
                    sum((score > score[i]) | ((score == score[i]) & (times < times[i])))
                )
            assert row["Dhit"] == int(bool(row["rank"]) and row["rank"] <= 16)
            for name in ["all", "short" if hi - lo <= 8 else "long"]:
                totals = counts[name]
                totals["new"] += int((~possible).sum()) * int(positive.any())
                totals["new_hit"] += int((~possible).sum()) * row["Dhit"]
                totals["shared_gain"] += int((possible & ~found).sum()) * row["Dhit"]
                totals["shared_loss"] += int(found.sum()) * (1 - row["Dhit"])
            checked += 384
    assert checked == 1089 * 384
    for k, c in counts.items():
        assert c["new"] / 384 == data["stats"][k]["stored"]["contrast"]["net"]
        assert (c["new_hit"] + c["shared_gain"] - c["shared_loss"]) / 384 == data[
            "stats"
        ][k]["hit"]["contrast"]["net"]
    avg = {k: {s: t / 384 for s, t in v.items()} for k, v in counts.items()}
    print(checked, avg)
    write(
        root / "grid_check.json",
        dict(checked=checked, grid=reader.sha(root / "grid.json"), averages=avg),
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
