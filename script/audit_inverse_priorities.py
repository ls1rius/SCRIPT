"""Sensitivity of the two donor orientations and joint success to letter ties."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_joint_readers import ARMS, DESIGN, read, reader, scale, write
from script.report_mid_ties import ORDERS, choices


def from_tops(tops, gold):
    if not tops or not set(tops) <= set(range(4)):
        raise ValueError("invalid top letters")
    return (ORDERS[np.arange(24), np.isin(ORDERS, tops).argmax(1)] == gold).astype(int)


def matrix(src, eq, mode, ids):
    old = {z["uid"]: z for z in read(eq / (mode + "_report.json"))["rows"]}
    rep = read(src / "report.json")
    rows = {z["uid"]: z for z in rep["rows"]}
    assert set(ids) == old.keys() == rows.keys()
    d = src / mode
    reader.clean.verify(d)
    assert read(d / "control/queue_status.json")["state"] == "complete"
    x = np.empty((len(ids), 25, 6), int)
    for i, u in enumerate(ids):
        r = old[u]
        assert rows[u]["key"] == r["key"]
        gold = r["gold"]
        for j, t in enumerate(ARMS):
            if j < 4:
                x[i, :24, j] = from_tops(r["tops"][t], gold)
                x[i, -1, j] = r["fp"][t]
            else:
                v = read(d / "shards/s0" / (t[4:] + "_" + u + ".json"))["inverse"]
                x[i, :, j] = choices(v["raw"], v["projected"], gold)
            assert x[i, 0, j] == rows[u]["ok"][t] and x[i, -1, j] == rows[u]["fp"][t]
    return x


def summarize(keys, x):
    assert x.shape == (len(keys), 25, 6)
    own, fwd, back = np.moveaxis(x[:, :, 1::2] - x[:, :, ::2], 2, 0)
    interaction = 2 * own - fwd - back
    out = {}
    for name, v, den in [("own", own, 1), ("interaction", interaction, 2)]:
        rules = {
            "".join("ABCD"[j] for j in order): scale(keys, v[:, k], den)
            for k, order in enumerate(ORDERS)
        }
        out[name] = {
            "common": scale(keys, v[:, :24].sum(1), 24 * den),
            "projected": scale(keys, v[:, -1], den),
            "priorities": rules,
            "passes": sum(t["ci"][0] > 0 and t["p"] < 0.05 for t in rules.values()),
            "range": [float(z(v[:, :24].sum(0)) / den) for z in (min, max)],
        }
    return out


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    parents = [ROOT / cfg[k] for k in ("small", "large")]
    joint = read(root / "report.json")
    assert reader.sha(parents[0] / "report.json") == joint["small_report"]
    assert reader.sha(parents[1] / "report.json") == cfg["large_report"]
    eq = ROOT / read(parents[0] / "design.json")["baseline"]
    rows = read(parents[0] / "report.json")["rows"]
    keys = {r["uid"]: r["key"] for r in rows}
    assert len(keys) == 1274 and len(set(keys.values())) == 83
    ids = sorted(keys)
    matrices = {
        m: matrix(d, eq, m, ids) for m, d in zip(("7b", "32b"), parents, strict=True)
    }
    matrices["joint"] = matrices["7b"] * matrices["32b"]
    stats = {}
    for m, x in matrices.items():
        z = summarize([keys[i] for i in ids], x)
        for k, field in (("ABCD", "ok"), ("projected", "fp")):
            actual = (
                z["interaction"]["projected"]
                if k == "projected"
                else z["interaction"]["priorities"][k]
            )
            if m == "joint":
                ref = joint["results"][field]["tests"]["joint"]["interaction"]
            else:
                ref = read(parents[int(m == "32b")] / "report.json")["stats"][field][
                    "average_interaction"
                ]
            assert actual == ref
        stats[m] = z
        print(
            m,
            [
                (
                    t,
                    s["passes"],
                    s["range"],
                    s["common"]["pp"],
                    s["common"]["ci"],
                    s["common"]["p"],
                )
                for t, s in z.items()
            ],
            flush=True,
        )
    write(
        root / "ties.json",
        {"design": DESIGN, "exploratory": True, "at": reader.now(), "stats": stats},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
