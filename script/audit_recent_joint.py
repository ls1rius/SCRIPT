"""Cross-check study overlap and summarize measured delay mixtures without refitting."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_recent_replica import PHASES, contrast, read, reader, write


def holm(p):
    labels = sorted(p, key=p.get)
    if any(not 0 <= p[k] <= 1 for k in labels):
        raise ValueError("invalid p-value")
    floor = 0
    out = {}
    for i, k in enumerate(labels):
        floor = min(1, max(floor, (len(labels) - i) * p[k]))
        out[k] = floor
    return out


def mixture(by_video):
    x = np.asarray(list(by_video.values()), float)
    if x.ndim != 2 or x.shape[1] != 4 or (x[:, 0] <= 0).any():
        raise ValueError("require counts and three deltas per video")
    sums = x.sum(axis=0)
    pts = sums[1:] / sums[0]
    rng = np.random.default_rng(1213)
    bs = x[rng.integers(len(x), size=(10000, len(x)))].sum(axis=1)
    b = bs[:, 1:] / bs[:, :1]
    weights = {str(i): [i / 100, 0, 1 - i / 100] for i in range(0, 101, 5)}
    weights["equal_three"] = [1 / 3] * 3
    out = {}
    for key, w in weights.items():
        sample = b @ w
        out[key] = {
            "weights": w,
            "pp": float(100 * (pts @ w)),
            "ci_pp": np.quantile(100 * sample, [0.025, 0.975]).tolist(),
        }
    switch = float(pts[2] / (pts[2] - pts[0])) if pts[2] * pts[0] < 0 else None
    return {"mixtures": out, "empirical_break_even_30_share": switch}


def study(base, local, edge, out):
    paths = [base, local, edge]
    a, b, c = [read(p / "report.json") for p in paths]
    assert all(o["complete"] for o in [a, b, c])
    assert read(base / "answers_check.json")["complete"]
    one = {r["uid"]: r for r in a["rows"]}
    two = {(r["uid"], r["phase"]): r for r in b["rows"]}
    three = {r["uid"]: r for r in c["rows"]}
    assert len(one) == len(three) == 164 and len(two) == 492 and set(one) == set(three)
    phases = list(dict(PHASES))
    table = {}
    for u, r in one.items():
        k = r["key"]
        assert k == three[u]["key"] and r["answer"] == three[u]["answer"]
        for phase in phases:
            item = two[u, phase]
            assert item["key"] == k and item["answer"] == r["answer"]
            assert item["times"]["global"] == r["times"][phase + "_W32"]
            assert item["ok"]["global"] == r["ok"][phase + "_W32"]
            metrics = {"W8": r["ok"][phase + "_W8"], **item["ok"]}
            if phase != "L600":
                for name in ("earlier", "later"):
                    metrics[name] = three[u]["ok"][phase + "_" + name]
            table.setdefault(phase, []).append({"key": k, "uid": u, "ok": metrics})
    panels = {}
    for name, left, right in [
        ("reserve", "global", "W8"),
        ("read", "uniform", "global"),
        ("boundary", "earlier", "later"),
    ]:
        clusters = {}
        deltas = {}
        for idx, phase in enumerate(phases):
            rows = table[phase]
            if left not in rows[0]["ok"]:
                continue
            deltas[phase] = contrast(rows, {left: 1, right: -1})
            for r in rows:
                rec = clusters.setdefault(r["key"], [0] * 4)
                rec[0] += int(idx == 0)
                rec[1 + idx] += r["ok"][left] - r["ok"][right]
        assert len(clusters) == 27
        panels[name] = {"estimates": deltas, "videos": clusters}
        if len(deltas) == 3:
            panels[name].update(mixture(clusters))
    assert panels["reserve"]["estimates"]["E30"]["net"] == a["primary"]["net"]
    assert (
        panels["read"]["estimates"]["E30"]["net"]
        - panels["read"]["estimates"]["L600"]["net"]
        == b["primary"]["net"]
    )
    assert (
        panels["boundary"]["estimates"]["E30"]["net"]
        - panels["boundary"]["estimates"]["M60"]["net"]
        == c["primary"]["ok"]["net"]
    )
    tests = {
        "reserve": a["primary"],
        "read": b["primary"],
        "boundary": c["primary"]["ok"],
    }
    adjusted = holm({k: v["video_sign_flip_p"] for k, v in tests.items()})
    artifacts = {str(p): reader.sha(p / "report.json") for p in paths}
    totals = {
        ph: {k: sum(r["ok"][k] for r in rows) for k in rows[0]["ok"]}
        for ph, rows in table.items()
    }
    write(
        out / "paired.json",
        {
            "at": reader.now(),
            "reports": artifacts,
            "n": 164,
            "videos": 27,
            "panels": panels,
            "tests": tests,
            "posthoc_holm": adjusted,
            "totals": totals,
        },
    )
    print(totals, adjusted)
    for k, p in panels.items():
        print(
            k,
            p.get("empirical_break_even_30_share"),
            p.get("mixtures", {}).get("equal_three"),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "local", "edge", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    study(a.base.resolve(), a.local.resolve(), a.edge.resolve(), a.out.resolve())
