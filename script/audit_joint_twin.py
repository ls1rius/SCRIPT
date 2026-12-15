"""Paired reader sensitivity of the byte-limited TwinPast effects on shared priorities."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_twin_scale import paired
from script.report_twin_capacity_order import metrics
from script.run_prefix_bits_32b import inputs, read, reader, write
from script.run_prefix_bits_qa import REF


def terms(y):
    small, large = y
    if small.shape != large.shape or small.shape[-2:] != (2, 720):
        raise ValueError("expected matching arm and priority order")
    a, b = (v[..., 1, :] - v[..., 0, :] for v in y)
    delta = (small * large)[..., 1, :] - (small * large)[..., 0, :]
    return {
        "joint": delta,
        "difference": b - a,
        "same_flip": np.where(a == b, a, 0),
        "small": a,
        "large": b,
    }


def run(root):
    prior, _, routes, groups, meta, _ = inputs(root)
    small = ROOT / read(root / "design.json")["qa"]
    indices = [u for ids in groups.values() for u in ids]
    stems = []
    outputs = []
    for src, m in ((small, "7b"), (root, "32b")):
        report = read(src / "report.json")
        assert report["complete"] and report["design"] == reader.sha(
            src / "design.json"
        )
        rows = {r["uid"]: r for r in report["rows"]}
        assert len(rows) == len(indices) == 350
        orig = prior / m / "shards/s0"
        new = src / m / "shards/s0"
        assert read(src / m / "assignments.json") == routes
        votes = []
        keys = []
        for u in indices:
            q = meta[u]
            keys.append(rows[u]["stem"])
            labels = ["ABCDEF".index(q["answer_" + b]) for b in "ab"]
            pair = []
            for b in "AB":
                key = u + "_" + b
                x = read(orig / (key + ".json"))
                for t, tag in REF.items():
                    name = routes[key][t]
                    v = read(new / (name + ".json")) if name else None
                    for a in "NB":
                        x[t + a] = v[a] if name else x[tag + a]
                pair.append(x)
            both = []
            for a in "NB":
                scores = []
                for t in "GFAEP":
                    k = t + a
                    v, hit = metrics(*[x[k]["raw"] for x in pair], *labels)
                    assert v == rows[u][k]
                    scores.append(hit)
                both.append(scores)
            votes.append(both)
        assert not stems or stems == keys
        stems = keys
        outputs.append(np.array(votes, int))
    assert len(set(stems)) == 329
    y = np.array(outputs)
    out = {}
    for key, (i, j) in {"FG": (0, 1), "EA": (2, 3), "PG": (0, 4), "PF": (1, 4)}.items():
        result = terms(np.take(y, [i, j], axis=3))
        table = {}
        for k, z in result.items():
            table[k] = {}
            for a, x in (("N", z[:, 0]), ("B", z[:, 1]), ("order", z[:, 0] - z[:, 1])):
                counts = x.sum(0)
                table[k][a] = {
                    **paired(stems, x.mean(axis=1)),
                    "range": [int(counts.min()), int(counts.max())],
                }
        out[key] = table
    assert (
        out["FG"]["large"]["N"]["ci95"] == read(root / "report.json")["primary"]["ci95"]
    )
    write(
        root / "joint_readers.json",
        {
            "exploratory": True,
            "source": [reader.sha(p / "report.json") for p in (small, root)],
            "at": reader.now(),
            "stats": out,
        },
    )
    print(out["FG"]["joint"]["N"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out.resolve())
