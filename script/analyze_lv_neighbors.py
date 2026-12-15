"""Post hoc test of temporal smoothing using only other retained images."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_context import (
    inputs,
    reader,
    read,
    write,
    Context,
    COUNT,
    ROOM,
    HEADER,
)
from script.report_mid_ties import inference


def main(root):
    _, dense, _ = inputs(root)
    cfg = read(dense / "design.json")
    labels = {r["uid"]: r["interval"] for r in read(ROOT / cfg["labels"])["rows"]}
    refs = {r["uid"]: r for r in read(root / "report.json")["rows"]}
    out = []
    for k, v in read(root / "metrics.json").items():
        p = root / "states" / k
        assert reader.sha(p) == v["sha"]
        obj = Context.restore(p.read_bytes())
        order = sorted(range(COUNT), key=lambda i: obj.images.info(i)[0])
        payload = [obj.images.payload(i) for i in order]
        ts = np.array([HEADER.unpack_from(p)[0] for p in payload]) / 1000
        x = np.array([np.frombuffer(p, np.int8, offset=ROOM) for p in payload], float)
        x /= np.linalg.norm(x, axis=1)[:, None]
        with np.load(ROOT / cfg["source"] / "gpu/shards/s0" / (k + ".npz")) as z:
            ids = z["uids"].tolist()
            scores = z["text"] @ x.T
        for uid, s in zip(ids, scores):
            if uid not in refs:
                continue
            old = refs[uid]
            lo, hi = labels[uid]
            prefix = np.argsort(-s, kind="stable")[:12]
            assert ts[prefix].tolist() == old["times"]["F"][:12]
            prev = np.r_[s[1], s[:-1]]
            nxt = np.r_[s[1:], s[-2]]
            r = dict(uid=uid, key=k, H=old["H"], F=old["F"], duration=hi - lo)
            for a, other in dict(next=nxt, prev=prev, smooth=(prev + nxt) / 2).items():
                z = s + other
                z[prefix] = -np.inf
                t = ts[np.argsort(-z, kind="stable")[:4]]
                r[a] = int(old["base"] or np.any((lo <= t) & (t < hi)))
            out.append(r)
    assert len(out) == 1089
    groups = {}
    for name, rows in [
        ("all", out),
        ("at_most_8s", [r for r in out if r["duration"] <= 8]),
        ("longer", [r for r in out if r["duration"] > 8]),
    ]:
        totals = {
            a: sum(r[a] for r in rows) for a in ["H", "F", "next", "prev", "smooth"]
        }
        tests = {
            a: inference(
                [r["key"] for r in rows], np.array([r["H"] - r[a] for r in rows])
            )
            for a in totals
            if a != "H"
        }
        print(name, len(rows), totals, {a: round(t["p"], 4) for a, t in tests.items()})
        groups[name] = dict(n=len(rows), totals=totals, tests=tests)
    write(root / "neighbors.json", dict(exploratory=True, groups=groups, rows=out))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
