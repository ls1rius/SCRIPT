"""Descriptive decomposition of two endpoint benchmarks, never a causal treatment effect."""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.fit_slot_rank import lv_labels, read, reader, write
from script.read_jitter import RecentKey8


def decompose(a, b):
    """[questions, covered, hits] matrices; symmetric change of two factors."""

    def rates(z):
        c = z[..., 1] / z[..., 0]
        r = z[..., 2] / z[..., 1]
        return c, r

    ca, ra = rates(a)
    cb, rb = rates(b)
    gap = ca * ra - cb * rb
    storage = (ca - cb) * (ra + rb) * 0.5
    selection = (ra - rb) * (ca + cb) * 0.5
    assert np.allclose(gap, storage + selection, atol=1e-12, rtol=0)
    return {
        "gap": gap,
        "coverage_term": storage,
        "read_term": selection,
        "conditional_gap": ra - rb,
        "coverage_gap": ca - cb,
    }


def counts(rows, rng):
    group = {}
    for r in rows:
        group.setdefault(r["key"], np.zeros(3, dtype=int))
        group[r["key"]] += [1, int(r["slots"] > 0), r["ok"]["raw"]]
    v = np.array(list(group.values()))
    m = len(v)
    samples = v[rng.integers(0, m, (10000, m))].sum(axis=1)
    return v.sum(axis=0), samples


def group_summary(rows):
    result = {}
    for a, b in [
        (0, 0),
        (1, 1),
        (2, 3),
        (4, 7),
        (8, 15),
        (16, 31),
        (32, 192),
        (1, 192),
    ]:
        part = [r for r in rows if a <= r["slots"] <= b]
        result[f"{a}-{b}"] = {
            "n": len(part),
            "random": sum(
                1 - math.comb(192 - r["slots"], 16) / math.comb(192, 16) for r in part
            ),
            **{k: sum(r["ok"][k] for r in part) for k in ["raw", "nms", "dp"]},
        }
    return result


def compare(nlq, lv):
    rng = np.random.default_rng(131201)
    a, x = counts(nlq, rng)
    b, y = counts(lv, rng)
    point = decompose(a, b)
    estimates = decompose(x, y)
    return {
        "counts": [a.tolist(), b.tolist()],
        "effects": {
            k: {
                "pp": 100 * v,
                "ci": np.quantile(estimates[k] * 100, [0.025, 0.975]).tolist(),
            }
            for k, v in point.items()
        },
    }


def standardize_short(nlq, lv):
    """Reweight NLQ slot-specific hit rates to the LV short-window slot mix."""
    rng = np.random.default_rng(131203)
    support = sorted({r["slots"] for r in lv if r["slots"]})
    assert support == list(range(1, 8))

    def tables(rows):
        groups = {}
        for r in rows:
            x = groups.setdefault(r["key"], np.zeros((8, 2), int))
            if r["slots"]:
                x[min(7, r["slots"] - 1)] += [1, r["ok"]["raw"]]
        arr = np.array(list(groups.values()))
        n = len(arr)
        weights = rng.multinomial(n, np.ones(n) / n, size=10000)
        return np.einsum("ij,jkl->ikl", np.vstack([np.ones(n), weights]), arr)

    a = tables(nlq)
    b = tables(lv)
    good = (a[:, :7, 0] > 0).all(axis=1)
    assert good[0] and not b[:, 7, 0].any()
    a, b = a[good], b[good]
    na = a[:, :, 0].sum(axis=1)
    nb = b[:, :, 0].sum(axis=1)
    fixed = (a[:, :7, 1] / a[:, :7, 0] * b[:, :7, 0]).sum(axis=1) / nb
    real = a[:, :, 1].sum(axis=1) / na
    target = b[:, :, 1].sum(axis=1) / nb
    effects = {
        "nlq": real,
        "lv": target,
        "adjusted_nlq": fixed,
        "composition": real - fixed,
        "residual": fixed - target,
    }
    return {
        "usable_draws": int(good.sum() - 1),
        "nlq": a[0].tolist(),
        "lv": b[0].tolist(),
        "effects": {
            k: {
                "pp": 100 * v[0],
                "ci": np.quantile(100 * v[1:], [0.025, 0.975]).tolist(),
            }
            for k, v in effects.items()
        },
    }


def run(out, nlq, lv, timing):
    base = ROOT / read(nlq / "design.json")["source"]
    src = ROOT / read(base / "design.json")["input"]
    a = read(nlq / "report.json")["rows"]
    b = read(lv / "report.json")["rows"]
    labels = lv_labels(lv)
    original = ROOT / read(lv / "design.json")["source"]
    f = original / "gpu/shards/s0"
    grids = {k: read(f / f"{k}.json")["times"] for k in {r["key"] for r in b}}
    gold = {r["id"]: r for r in read(src / "matches.json")["val"]}
    for dataset, rows in [("nlq", a), ("lv", b)]:
        for r in rows:
            u = r["uid"]
            label = (labels if dataset == "lv" else gold)[u]
            assert label["video"] == r["key"]
            ts = (
                grids[r["key"]]
                if dataset == "lv"
                else np.array(RecentKey8(8).sites(540)) / 3
            )
            valid = {i for i, t in enumerate(ts) if label["lo"] <= t < label["hi"]}
            assert r.setdefault("slots", len(valid)) == len(valid)
            assert {
                name: int(bool(valid.intersection(indices)))
                for name, indices in r["ids"].items()
            } == r["ok"]
    times = read(timing / "report.json")["rows"]
    ref = {r["uid"]: r for r in b}
    for r in times:
        g = labels[r["uid"]]
        valid = {i for i, t in enumerate(grids[r["key"]]) if g["lo"] <= t < g["hi"]}
        assert ref[r["uid"]]["slots"] == len(valid)
        assert {
            name: int(bool(valid.intersection(indices)))
            for name, indices in r["ids"].items()
        } == r["ok"]
    assert len(times) == len(b) == 1089 and len(a) == 444
    result = {
        "at": reader.now(),
        "complete": True,
        "all": compare(a, b),
        "short": compare(
            [r for r in a if gold[r["uid"]]["hi"] - gold[r["uid"]]["lo"] <= 60],
            [r for r in b if r["width"] <= 60],
        ),
        "nlq": group_summary(a),
        "lv": group_summary(b),
    }
    result["short_adjusted"] = standardize_short(
        [r for r in a if gold[r["uid"]]["hi"] - gold[r["uid"]]["lo"] <= 60],
        [r for r in b if r["width"] <= 60],
    )
    out.mkdir(exist_ok=True)
    write(out / "report.json", result)
    print(result["all"], result["short"])
    print(result["nlq"]["1-192"], result["lv"]["1-192"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["out", "nlq", "lv", "timing"]:
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    run(a.out.resolve(), a.nlq, a.lv, a.timing)
