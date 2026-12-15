"""Post hoc matched replacement decomposition and independent S/V reconstruction."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_mini import Mini, COUNT, HEADER, ROOM, inputs, reader, read, write
from script.report_mid_ties import inference


def main(root):
    cfg = read(root / "design.json")
    mini = ROOT / cfg["mini"]
    _, dense, _ = inputs(mini)
    spec = read(dense / "design.json")
    src = ROOT / spec["source"]
    refs = {r["uid"]: r for r in read(root / "report.json")["rows"]}
    labels = {r["uid"]: r["interval"] for r in read(ROOT / spec["labels"])["rows"]}
    rows = []
    for k, v in read(mini / "metrics.json").items():
        path = mini / "states" / k
        assert reader.sha(path) == v["sha"]
        obj = Mini.restore(path.read_bytes())
        records = obj.records()
        ids = sorted(obj.ordinal(j) for j in range(COUNT))
        tags = []
        slots = []
        for i in ids:
            row = records[i]
            tags.append(
                tuple(row["state"])
                if (row["state"] > 0).sum() >= 3
                else (-1, *row["raw"])
            )
            slots.append(obj.evidence(i))
        ts = np.array([HEADER.unpack_from(p)[0] / 1000 for p in slots])
        mat = np.array(
            [np.frombuffer(p, np.int8, offset=ROOM) for p in slots], np.float32
        )
        mat /= np.linalg.norm(mat, axis=1)[:, None]
        with np.load(src / "gpu/shards/s0" / (k + ".npz")) as data:
            order = np.argsort(-(data["text"] @ mat.T), kind="stable")
            uids = data["uids"].tolist()
        for u, rank in zip(uids, order):
            if u not in refs:
                continue
            r = refs[u]
            assert r["times"]["D"] == ts[rank[:16]].tolist()
            codes = [tags[j] for j in rank]
            s = (
                list(range(8))
                + [i for i in range(8, len(rank)) if codes.index(codes[i]) == i][:8]
            )
            v = list(range(8))
            for i in range(8, len(rank)):
                if np.max(mat[rank[v]] @ mat[rank[i]]) < np.float32(0.90):
                    v.append(i)
                if len(v) == 16:
                    break
            lo, hi = labels[u]
            for a, indices in [("S", s), ("V", v)]:
                indices.extend(
                    [j for j in range(8, len(rank)) if j not in indices][
                        : 16 - len(indices)
                    ]
                )
                assert ts[rank[indices]].tolist() == r["times"][a]
                keep = [i for i in indices if i < 16]
                add = [i for i in indices if i >= 16]
                n = len(add)
                plain = list(range(16 - n))
                extra = list(range(16, 16 + n))
                cases = dict(
                    both=indices,
                    drop=keep + extra,
                    add=plain + add,
                    plain=plain + extra,
                )
                assert all(
                    len(set(p)) == 16 and sum(i >= 16 for i in p) == n
                    for p in cases.values()
                )
                hits = {
                    name: int(any(lo <= ts[rank[i]] < hi for i in p))
                    for name, p in cases.items()
                }
                assert hits["both"] == r[a]
                rows.append(dict(uid=u, key=k, arm=a, n=n, **hits))
    stats = {}
    for a in "SV":
        group = [r for r in rows if r["arm"] == a]
        assert len(group) == 1089
        tests = {}
        for x, y in [
            ("both", "plain"),
            ("both", "drop"),
            ("both", "add"),
            ("drop", "plain"),
            ("add", "plain"),
        ]:
            delta = np.array([r[x] - r[y] for r in group])
            tests[x + "_" + y] = inference([r["key"] for r in group], delta)
        totals = {
            k: sum(r[k] for r in group) for k in ["both", "plain", "add", "drop", "n"]
        }
        print(a, totals, {k: round(v["p"], 4) for k, v in tests.items()})
        stats[a] = dict(totals=totals, tests=tests)
    write(root / "matched.json", dict(exploratory=True, stats=stats, rows=rows))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
