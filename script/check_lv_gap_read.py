"""Independent greedy masking and per-question averaging across correlated stores."""

import sys, numpy as np
from pathlib import Path
from script.report_lv_gap_read import (
    read,
    write,
    reader,
    inputs,
    ROOT,
    DESIGN,
    ARMS,
    Gap,
    AsOf,
    ROOM,
    verify,
)
from script.report_mid_ties import inference


def audit(root):
    d = read(root / "report.json")
    assert d["design"] == DESIGN
    src = ROOT / read(root / "design.json")["source"]
    old = ROOT / read(src / "design.json")["prior"]
    _, dense, _ = inputs(src)
    cfg = read(dense / "design.json")
    base = ROOT / cfg["source"]
    refs = read(src / "report.json")
    labels = {r["uid"]: r["interval"] for r in read(ROOT / cfg["labels"])["rows"]}
    rows = {r["uid"]: r for r in d["rows"]}
    checked = 0
    for c in refs["checks"]:
        k = c["key"]
        with np.load(base / "gpu/shards/s0" / (k + ".npz")) as z:
            text = z["text"]
        for a in ARMS:
            p, cls = (src, Gap) if a.endswith("G") else (old, AsOf)
            s = cls.restore((p / "states" / (k + "." + a)).read_bytes())
            ids = s.sites().argsort()
            t = s.records()["ms"][s.sites()[ids]] / 1000
            x = np.array(
                [np.frombuffer(s.slot(i), np.int8, offset=4 + ROOM) for i in ids],
                np.float32,
            )
            x /= np.sqrt((x * x).sum(axis=1))[:, None]
            sim = x @ x.T >= 0.90
            for uid, order in zip(
                c["ids"], np.argsort(-(text @ x.T), kind="stable"), strict=True
            ):
                if uid not in rows:
                    continue
                keep = order[:8].tolist()
                mask = sim[keep].any(axis=0)
                while len(keep) < 16:
                    eligible = order[~mask[order]]
                    if not len(eligible):
                        break
                    keep.append(eligible[0])
                    mask |= sim[keep[-1]]
                seq = t[list(dict.fromkeys(keep + order.tolist()))[:16]]
                r = rows[uid]
                assert seq.tolist() == r["times"][a + "V"]
                lo, hi = labels[uid]
                for b in "DUXV":
                    assert int(any(lo <= j < hi for j in r["times"][a + b])) == r[a + b]
                checked += 1
    assert checked == 1089 * len(ARMS)
    keys = [r["key"] for r in rows.values()]
    tests = {}
    for b, c in ["VD", "UD", "UX", "VU"]:
        delta = np.array(
            [sum(r[a + b] - r[a + c] for a in ARMS) for r in rows.values()]
        )
        z = inference(keys, delta)
        n = len(ARMS)
        out = dict(
            net=z["net"] / n,
            pp=z["pp"] / n,
            p=z["p"],
            ci=(np.array(z["ci"]) / n).tolist(),
        )
        verify(keys, delta, n, out)
        tests[b + c] = out
    print(tests)
    write(
        root / "audit.json",
        dict(
            checked=checked, report=reader.sha(root / "report.json"), exploratory=tests
        ),
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
