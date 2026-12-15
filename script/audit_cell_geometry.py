"""Distinguish changes in geometric time coverage from query-list alignment."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_cell_transfer import (
    ARMS,
    banks,
    collect,
    indices,
    read,
    reader,
    spread,
    write,
)
from script_core.cell_geometry import coverage, own_other, recenter

DESIGN = "a1dff4324d696e1bed26feaf227e411bd5cbf29e6a7d72eccc51e015f7513ea7"
DURATIONS = (0.5, 1.0, 2.0)
FIELDS = ("hit", "chance", "excess", "cyclic", "cyclic_excess")
STEPS = {"capacity": (3, 0), "index": (1, 0), "pixels": (2, 1), "repeat": (3, 2)}


def streams(spec, tag):
    if tag == "lv":
        data, src = collect(ROOT / spec["source"])
        for k, qs in data.items():
            d = src[k]
            span = read(d / "states" / k / "metadata.json")["samples"]
            bounds = {
                u: g["bounds"]
                for u, g in read(d / "evaluation.json").items()
                if g["bounds"]
            }
            yield (
                list(qs),
                span,
                np.array([[q["selections"][a] for a in ARMS] for q in qs.values()]),
                bounds,
            )
    else:
        root = ROOT / spec["nlq"]
        labels = read(ROOT / read(root / "design.json")["input"] / "matches.json")[
            "val"
        ]
        bounds = {g["id"]: (g["lo"], g["hi"]) for g in labels}
        fine = spread(532, 184) + list(range(532, 540))
        coarse = spread(532, 56) + list(range(532, 540))
        for _, ids, _, t, scores in banks(root, False):
            if len(ids) > 1:
                lists = [indices(fine, coarse, v) for v in scores]
                yield (
                    ids,
                    180,
                    np.array([[t[p[a]] for a in ARMS] for p in lists]),
                    bounds,
                )


def measure(t, i, lo, hi, span):
    assert t.shape[1:] == (4, 16)
    hit = own_other(((lo <= t) & (t < hi)).any(axis=-1), i)
    chance = own_other(coverage(t, hi - lo, span), i)
    cyclic = own_other(coverage(t, hi - lo, span, cyclic=True), i)
    return np.stack([hit, chance, hit - chance, cyclic, hit - cyclic])


def build(spec, tag, old):
    ref = {r["uid"]: r for r in old[tag]["rows"]}
    rows = []
    for ids, span, t, bounds in streams(spec, tag):
        for i, u in enumerate(ids):
            if u not in bounds:
                continue
            x, y = bounds[u]
            lo, hi = max(x, 0), min(y, span)
            assert hi > lo
            m = measure(t, i, lo, hi, span)
            prev = ref[u]
            actual = np.array([[prev[b][a] for a in ARMS] for b in ("own", "other")])
            np.testing.assert_allclose(m[0], actual, atol=1e-12, rtol=0)
            assert prev["donors"] == len(ids) - 1
            levels = {"actual": m.tolist()}
            spacing = span / 64
            for length in DURATIONS:
                p, q = recenter(lo, hi, span, spacing * length)
                levels[str(length)] = measure(t, i, p, q, span).tolist()
            rows.append(
                {
                    "uid": u,
                    "key": prev["key"],
                    "clip": prev["clip"],
                    "clipped": lo != x or hi != y,
                    "duration": hi - lo,
                    "spacing": spacing,
                    "ratio": (hi - lo) / spacing,
                    "levels": levels,
                }
            )
    assert len(rows) == len(ref) and set(ref) == {r["uid"] for r in rows}
    return rows


def summarize(rows, level):
    vals = np.array([r["levels"][level] for r in rows])
    vals = np.concatenate((vals, vals[:, :, 0:1] - vals[:, :, 1:2]), axis=2)
    ids = np.unique([r["key"] for r in rows], return_inverse=True)[1]
    v = int(ids.max() + 1)
    draws = np.random.default_rng(1213).integers(v, size=(10000, v))
    weights = np.zeros((len(draws), v))
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1.0)
    weights /= (weights @ np.bincount(ids))[:, None]
    out = {"n": len(rows), "videos": v}
    means = vals.mean(axis=0)
    for step, (right, left) in STEPS.items():
        diff = vals[..., right] - vals[..., left]
        sums = np.zeros((v, *diff.shape[1:]))
        np.add.at(sums, ids, diff)
        boots = weights @ sums.reshape(v, -1)
        ci = np.quantile(boots, [0.025, 0.975], axis=0).reshape(2, *diff.shape[1:])
        out[step] = {}
        for j, label in enumerate(("own", "other", "paired")):
            out[step][label] = {
                field: {"mean": float(diff[:, k, j].mean()), "ci": ci[:, k, j].tolist()}
                for k, field in enumerate(FIELDS)
            }
    out["means"] = means.tolist()
    return out


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    src = ROOT / read(root / "design.json")["source"]
    old = read(src / "report.json")
    assert old["complete"]
    spec = read(src / "design.json")
    result = {
        "fields": FIELDS,
        "arms": ARMS,
        "groups": ["own", "other", "paired"],
        "design": DESIGN,
    }
    for tag in ("lv", "nlq"):
        rows = build(spec, tag, old)
        stats = {k: summarize(rows, k) for k in rows[0]["levels"]}
        for step in STEPS:
            for label in ("own", "other", "paired"):
                ref = old[tag]["stats"]["all"][label][step]
                new = stats["actual"][step][label]["hit"]
                assert abs(ref["mean"] - new["mean"]) < 1e-12
        groups = {}
        for i in range(4):
            subset = [
                r
                for r in rows
                if int(np.searchsorted(DURATIONS, r["ratio"], side="right")) == i
            ]
            if subset:
                groups[str(i)] = summarize(subset, "actual")
        medians = {
            k: float(np.median([r[k] for r in rows]))
            for k in ("ratio", "duration", "spacing")
        }
        result[tag] = {
            "rows": rows,
            "stats": stats,
            "groups": groups,
            "medians": medians,
            "clipped": sum(r["clipped"] for r in rows),
        }
        print(
            tag,
            medians,
            [g["n"] for g in groups.values()],
            stats["actual"]["capacity"]["paired"],
            flush=True,
        )
    write(root / "report.json", dict(result, complete=True, at=reader.now()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
