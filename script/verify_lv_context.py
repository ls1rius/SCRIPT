"""Recompute context ranking with float64 and report sensitivity to rounding."""

from pathlib import Path
import sys, struct, json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_context import inputs, reader, read, ROOM, SIZE, COUNT
from script_core.lv_local import Local


def run(root):
    _, dense, _ = inputs(root)
    cfg = read(dense / "design.json")
    labels = {r["uid"]: r["interval"] for r in read(ROOT / cfg["labels"])["rows"]}
    result = read(root / "report.json")
    assert result["complete"]
    rows = {r["uid"]: r for r in result["rows"]}
    tally = {a: dict(rank_diff=0, set_diff=0, hit_diff=0, hits=0) for a in "FHQXT"}
    n = 0
    for k, v in read(root / "metrics.json").items():
        p = root / "states" / k
        assert reader.sha(p) == v["sha"]
        b = p.read_bytes()
        m = Local.restore(b[:SIZE])
        items = []
        for j in range(COUNT):
            payload = m.images.payload(j)
            t = struct.unpack_from("<I", payload)[0] / 1000
            x = np.frombuffer(payload, np.int8, offset=ROOM).astype(float)
            sign = np.array(
                [
                    int(c) * 2 - 1
                    for c in format(
                        int.from_bytes(b[SIZE + 96 * j : SIZE + 96 * (j + 1)], "big"),
                        "0768b",
                    )
                ],
                float,
            )
            items.append(
                (
                    t,
                    x / np.linalg.norm(x),
                    sign / 768**0.5,
                    np.where(x < 0, -1.0, 1.0) / 768**0.5,
                )
            )
        times, x, h, q = map(np.array, zip(*sorted(items)))
        with np.load(ROOT / cfg["source"] / "gpu/shards/s0" / (k + ".npz")) as data:
            for uid, vec in zip(data["uids"].tolist(), data["text"]):
                if uid not in rows:
                    continue
                r = rows[uid]
                n += 1
                lo, hi = labels[uid]
                f = x @ vec
                ctx = h @ vec
                prefix = sorted(range(COUNT), key=lambda i: -f[i])[:12]
                rest = sorted(set(range(COUNT)) - set(prefix))
                for a, scores in dict(
                    F=f,
                    H=f + ctx,
                    Q=f + q @ vec,
                    X=f + np.r_[ctx[76:], ctx[:76]],
                    T=ctx,
                ).items():
                    seq = times[
                        prefix + sorted(rest, key=lambda i: -scores[i])[:4]
                    ].tolist()
                    old = r["times"][a]
                    hit = int(any(lo <= t < hi for t in seq))
                    z = tally[a]
                    z["rank_diff"] += int(seq != old)
                    z["set_diff"] += int(set(seq) != set(old))
                    z["hit_diff"] += int(hit != r[a])
                    z["hits"] += hit
    assert n == len(rows) == 1089
    print(
        json.dumps(
            dict(n=n, report=reader.sha(root / "report.json"), float64=tally), indent=2
        )
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
