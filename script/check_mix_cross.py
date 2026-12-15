"""Verify exclusion via the training objective's gradient and check each scored action."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_mixed import reconstruct
from script.check_recent_answers import score_index
from script.check_recent_replica import exact
from script.read_jitter import HEADER, RecentKey8, read, write


def audit(root, prepare=False):
    cfg = read(root / "design.json")
    models = read(root / "models.json")
    details = read(root / "details.json")
    data = []
    counts = Counter()
    seq = {}
    old = {}
    for src in cfg["sources"]:
        base = ROOT / src
        old.update(score_index(base))
        for f in sorted(base.glob("**/gpu-32/shards/s0/*.json")):
            for u, phases in read(f).get("rows", {}).items():
                for p, v in phases.items():
                    s = np.array(v["scores"])
                    tail = (s[160:] - np.mean(s[:160])) / max(s[:160].std(), 1e-8)
                    top = np.argsort(-s, kind="stable")[:16]
                    x = [tail.mean(), tail.max(), np.mean(top >= 160)]
                    data.append((f.stem, u, p, x))
                    b = RecentKey8.restore(
                        (f.parent / f.stem / (str(v["n"]) + ".bin")).read_bytes(), 32
                    )
                    times = [
                        HEADER.unpack_from(packet)[0] / 1000
                        for packet in b.entries.values()
                    ]
                    seq[u, p] = reconstruct(times, s)
    assert len(data) == len(seq) == 714
    gradients = []
    for k, rec in models.items():
        fit = [r for r in data if r[0] != k]
        assert (
            sorted({r[0] for r in fit}) == rec["train_keys"]
            and len(fit) == rec["samples"]
        )
        cf = Counter(r[2] for r in fit)
        weight = np.array([len(fit) / (3 * cf[p]) for _, _, p, _ in fit])
        x = np.array([r[-1] for r in fit])
        y = np.array([r[2] == "E30" for r in fit], dtype=float)
        a = np.array(rec["params"]["weight"])
        b = rec["params"]["bias"]
        residual = weight * (1 / (1 + np.exp(-(x @ a + b))) - y)
        # Logistic C=1, L2 on the standardized coefficients only.
        std = x.std(axis=0)
        grad = np.r_[
            residual.sum(), ((x - x.mean(axis=0)) / std).T @ residual + a * std
        ] / len(fit)
        gradients.append(float(np.max(np.abs(grad))))
    assert max(gradients) < 1e-6 and len(gradients) == 39
    for k, u, p, x in data:
        m = models[k]["params"]
        flag = bool(np.dot(x, m["weight"]) + m["bias"] >= 0)
        assert flag == details[u][p]["switch"]
        counts[p] += int(flag)
    for folder in root.glob("part-*"):
        for k, items in read(folder / "cases.json").items():
            for u, q in items.items():
                assert old[u][:2] == (k, q["prompt"])
                for p, times in q["selections"].items():
                    assert seq.pop((u, p)) == times
    assert not seq
    result = {
        "n": len(data),
        "max_gradient": max(gradients),
        "folds": len(models),
        "switch": counts,
    }
    if not prepare:
        report = read(root / "report.json")
        lookup = {(r["uid"], r["phase"]): r for r in report["rows"]}
        new = score_index(root)
        net = Counter()
        for k, u, p, _ in data:
            r = lookup[u, p]
            a = old[u][2][p + "_W32"]
            v = new[u][2][p] if details[u][p]["switch"] else a
            y = "ABCD".index(r["answer"])
            d = int(np.argmax(v["raw"]) == y) - int(np.argmax(a["raw"]) == y)
            assert d == r["ok"]["adaptive"] - r["ok"]["W32"]
            net[k] += d
        test = report["all"]["pairs"]["adaptive_W32"]["ok"]
        assert (
            sum(net.values()) == test["net"]
            and exact(list(net.values())) == test["video_sign_flip_p"]
        )
        result.update(complete=True, net=sum(net.values()), p=exact(list(net.values())))
    write(root / ("fit_check.json" if prepare else "checked.json"), result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prepare", action="store_true")
    a = p.parse_args()
    audit(a.out.resolve(), a.prepare)
