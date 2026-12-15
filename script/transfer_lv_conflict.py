"""Test whether forecast-based grouping helps retrieve timestamped visual evidence."""

import sys
from pathlib import Path
import numpy as np
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_mini import Mini, COUNT, reader, read, write, inputs, ROOM, HEADER
from script.report_lv_diverse import choose
from script.report_mid_ties import inference


def groups(records, ids):
    out = {a: [] for a in "SCJB"}
    for i in ids:
        r = records[i]
        past = []
        for t in range(i, max(-1, i - 4), -1):
            past.append(records[t]["raw"].tolist())
            if records[t]["reset"]:
                break
        confirmed = r["state"].tolist()
        if np.count_nonzero(confirmed) < 3:
            for tags in out.values():
                tags.append((0, *past[0]))
            continue
        tags = {a: [1] for a in out}
        for j, old in enumerate(confirmed):
            recent = [r[j] for r in past]
            x = recent[0]
            tags["S"].append(old)
            if old and old != x:
                tags["B"].append(x)
                tags["C"].append(old if recent.count(old) > recent.count(x) else x)
                tags["J"].append(old if recent[1:] == [old] * 3 else x)
            else:
                for a in "BCJ":
                    tags[a].append(old)
        for a in out:
            out[a].append(tuple(tags[a]))
    return out


def main(root):
    cfg = read(root / "transfer.json")
    diverse = ROOT / cfg["diverse"]
    assert reader.sha(diverse / "report.json") == cfg["sha"]
    refs = {r["uid"]: r for r in read(diverse / "report.json")["rows"]}
    mini = ROOT / read(root / "design.json")["mini"]
    _, dense, _ = inputs(mini)
    spec = read(dense / "design.json")
    base = ROOT / spec["source"]
    labels = {r["uid"]: r["interval"] for r in read(ROOT / spec["labels"])["rows"]}
    rows = []
    changed = Counter()
    for k, v in read(mini / "metrics.json").items():
        p = mini / "states" / k
        assert reader.sha(p) == v["sha"]
        s = Mini.restore(p.read_bytes())
        idx = sorted(s.ordinal(j) for j in range(COUNT))
        tags = groups(s.records(), idx)
        for a, g in tags.items():
            changed[a] += sum(x != y for x, y in zip(g, tags["S"]))
        payload = [s.evidence(i) for i in idx]
        ts = np.array([HEADER.unpack_from(b)[0] / 1000 for b in payload])
        x = np.stack([np.frombuffer(b, np.int8, offset=ROOM) for b in payload]).astype(
            np.float32
        )
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        with np.load(base / "gpu/shards/s0" / (k + ".npz")) as data:
            ranks = np.argsort(-(data["text"] @ x.T), kind="stable")
            for u, rank in zip(data["uids"].tolist(), ranks):
                if u not in refs:
                    continue
                times = {
                    a: ts[choose(rank.tolist(), g)].tolist() for a, g in tags.items()
                }
                assert times["S"] == refs[u]["times"]["S"]
                lo, hi = labels[u]
                rows.append(
                    dict(
                        uid=u,
                        key=k,
                        times=times,
                        **{
                            a: int(any(lo <= t < hi for t in seq))
                            for a, seq in times.items()
                        }
                    )
                )
    assert len(rows) == 1089
    stats = {}
    for a in "SCJB":
        diff = np.array([r[a] - r["S"] for r in rows])
        stats[a] = dict(
            changed_slots=changed[a],
            ordered=sum(r["times"][a] != r["times"]["S"] for r in rows),
            sets=sum(set(r["times"][a]) != set(r["times"]["S"]) for r in rows),
            total=sum(r[a] for r in rows),
            gain=int(sum(diff > 0)),
            loss=int(sum(diff < 0)),
            test=inference([r["key"] for r in rows], diff),
        )
        print(
            a, {k: v for k, v in stats[a].items() if k != "test"}, stats[a]["test"]["p"]
        )
    write(root / "transfer_report.json", dict(exploratory=True, stats=stats, rows=rows))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
