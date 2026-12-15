"""Assess phase prediction with video bootstrap and validate the frozen gate independently."""

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_jitter import read, reader, write


def check(root):
    base = ROOT / read(root / "design.json")["test"]
    params = read(root / "model.json")
    data = read(root / "report.json")
    rows = {(r["uid"], r["phase"]): r for r in data["rows"]}
    verified = set()
    videos = sorted({r["key"] for r in rows.values()})
    observed = {r["uid"]: r for r in read(base / "report.json")["rows"]}
    for path in sorted(base.glob("*/gpu-32/shards/s0/*.json")):
        for u, z in read(path).get("rows", {}).items():
            for p, record in z.items():
                s = np.array(record["scores"])
                d = (s[160:] - s[:160].mean()) / max(1e-8, s[:160].std())
                top = sorted(range(192), key=lambda i: (-s[i], i))[:16]
                recent = sum(i >= 160 for i in top) / 16
                a, b, c = params["weight"]
                l = params["bias"] + a * d.mean() + b * d.max() + c * recent
                r = rows[u, p]
                assert math.isclose(r["prob"], 1 / (1 + math.exp(-l)), rel_tol=1e-12)
                arm = "uniform" if l >= 0 else "W32"
                assert r["choice"] == arm and r["key"] == path.stem
                for field in ["hits", "ok", "credit"]:
                    assert r[field]["route"] == observed[u][field][p + "_" + arm]
                assert (u, p) not in verified
                verified.add((u, p))
    assert verified == set(rows) and len(rows) == 843 and len(videos) == 42
    x, y = [
        [r for r in rows.values() if (r["phase"] == "R0") == flag]
        for flag in (True, False)
    ]
    ix, iy = [np.array([videos.index(r["key"]) for r in group]) for group in [x, y]]
    diff = np.subtract.outer([r["prob"] for r in x], [r["prob"] for r in y])
    totals = np.zeros((len(videos), len(videos)))
    np.add.at(totals, (ix[:, None], iy[None, :]), (diff > 0) + 0.5 * (diff == 0))
    auc = totals.sum() / diff.size
    assert abs(auc - data["auc"]) < 1e-12
    rng = np.random.default_rng(1213)
    w = rng.multinomial(len(videos), np.ones(len(videos)) / len(videos), size=10000)
    draws = np.sum((w @ totals) * w, axis=1) / (
        (w @ np.bincount(ix)) * (w @ np.bincount(iy))
    )
    paired = {
        p: sum(rows[u, "R0"]["prob"] > rows[u, p]["prob"] for u in observed)
        for p in ["R32", "R568"]
    }
    leave = [
        (totals.sum() - totals[i].sum() - totals[:, i].sum() + totals[i, i])
        / ((ix != i).sum() * (iy != i).sum())
        for i in range(len(videos))
    ]
    net = Counter()
    for r in rows.values():
        net[r["key"]] += r["ok"]["route"] - r["ok"]["W32"]
    checks = {
        "complete": True,
        "at": reader.now(),
        "n": len(rows),
        "auc": auc,
        "interval": np.quantile(draws, [0.025, 0.975]).tolist(),
        "auc_drop_one": [min(leave), max(leave)],
        "paired_greater": paired,
        "net_drop_one": [
            sum(net.values()) - max(net.values()),
            sum(net.values()) - min(net.values()),
        ],
    }
    write(root / "checked.json", checks)
    print(checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    check(p.parse_args().out.resolve())
