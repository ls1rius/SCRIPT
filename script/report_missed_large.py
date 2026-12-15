"""Cross-reader matched evaluation and paired subgroup differences."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_index_route import checked, choices, stat, validate
from script.report_missed_evidence import ARMS, describe
from script.run_missed_large import DESIGN, inputs, read, reader, write


def subgroup_diff(keys, x, single):
    """One common cluster resample, separate denominators for each subgroup."""
    if (
        x.shape != (len(keys), 3, 25)
        or single.shape != (len(keys),)
        or single.dtype != bool
        or single.all()
        or not single.any()
    ):
        raise ValueError("need both subgroups")
    _, index = np.unique(keys, return_inverse=True)
    n = int(index.max() + 1)
    draws = np.random.default_rng(1213).integers(n, size=(10000, n))
    delta = 100 * (x[:, 0, :24].astype(float) - x[:, 1, :24]).mean(axis=1)

    def mean(mask):
        sums = np.bincount(index[mask], weights=delta[mask], minlength=n)
        counts = np.bincount(index[mask], minlength=n)
        denom = counts[draws].sum(1)
        return np.divide(
            sums[draws].sum(1), denom, out=np.full(len(draws), np.nan), where=denom > 0
        )

    d = mean(single) - mean(~single)
    if not np.isfinite(d).any():
        raise ValueError("no valid resamples")
    return {
        "single": float(delta[single].mean()),
        "multiple": float(delta[~single].mean()),
        "difference": float(delta[single].mean() - delta[~single].mean()),
        "ci": np.nanquantile(d, [0.025, 0.975]).tolist(),
        "valid": int(np.isfinite(d).sum()),
    }


def combine(keys, x, y, single):
    # x and y have the same question, image intervention and priority order.
    if (
        x.shape != y.shape
        or x.shape != (len(keys), 3, 25)
        or not np.isin(x, [0, 1]).all()
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("incompatible readers")
    gap = y.astype(int) - x.astype(int)
    return {
        "joint": describe(keys, x * y),
        "difference": stat(keys, gap[:, 0] - gap[:, 1]),
        "subgroups": {
            "7b": subgroup_diff(keys, x, single),
            "32b": subgroup_diff(keys, y, single),
        },
    }


def report(root, watch):
    jobs, banks, selection, anchors, small, parent = inputs(root)
    d = root / "32b"
    reader.clean.verify(d)
    assert (
        reader.sha(d / "design.json") == DESIGN
        and read(d / "control/queue_status.json")["state"] == "complete"
    )
    f = d / "shards/s0"
    assert (
        read(f / "progress.json")["completed"] == 298
        and read(f / "gate.json")["delta"] == 0
    )
    for k, z in (("anchors", anchors), ("queries", jobs), ("selection", selection)):
        assert read(d / (k + ".json")) == z
    for k, path in banks.items():
        assert (d / "banks" / k).resolve(strict=True) == path
    for tag, anchor in anchors.items():
        u = anchor["uid"]
        got = read(f / (u + ".json"))
        validate(got, jobs[tag + "_control"][u])
        assert got["matched"]["raw"] == anchor["raw"]
    path = parent / "32b_own.json"
    while watch and not path.exists():
        if read(parent / "32b/control/queue_status.json")["state"] == "failed":
            raise RuntimeError("parent failed")
        time.sleep(20)
    own = read(path)
    assert own["complete"] and own["matrix_sha"] == reader.sha(parent / "32b_own.npz")
    with np.load(parent / "32b_own.npz") as source:
        expected = dict(zip(source["uids"], source["KN"], strict=True))
    cfg = read(parent / "design.json")
    data = ROOT / cfg["eq"] / "32b_report.json"
    assert reader.sha(data) == cfg["eq_sha"]["32b"]
    labels = {r["uid"]: r for r in read(data)["rows"]}
    ids = list(selection)
    keys = np.array([selection[u]["key"] for u in ids])
    with np.load(small / "paired.npz") as z:
        assert (
            z["uids"].tolist() == ids
            and np.array_equal(keys, z["keys"])
            and tuple(z["arms"]) == ARMS
        )
        x = z["answers"]
    exceptions = []
    output = []
    old = read(small / "7b/queries.json")
    for u, k in zip(ids, keys, strict=True):
        assert labels[u]["key"] == k
        views = old["index_missed_" + k][u]["views"]
        path = f / (u + ".json")
        assert set(read(path)) == set(ARMS[:2])
        group = [checked(path, t, views[t], exceptions) for t in ARMS[:2]]
        group.append(
            checked(
                parent / "32b/shards/s0" / ("KN_" + u + ".json"),
                "read",
                views["base"],
                exceptions,
            )
        )
        assert len({z["tokens"] for z in group}) == 1
        row = [choices(v["raw"], v["projected"], labels[u]["gold"]) for v in group]
        assert np.array_equal(row[-1], expected[u])
        output.append(row)
    y = np.asarray(output)
    single = np.array([selection[u]["stored"] == 1 for u in ids])
    groups = {
        "all": np.ones(len(ids), bool),
        "single": single,
        "multiple": ~single,
        "same_position": np.array([selection[u]["gap"] == 0 for u in ids]),
        "short": np.array([selection[u]["duration"] <= 60 for u in ids]),
    }
    stats = {k: describe(keys[m], y[m]) for k, m in groups.items()}
    assert describe(keys, x) == read(small / "report.json")["stats"]["all"]
    primary = stats["all"]["tests"]["target-placebo"]["mean_rule"]
    np.savez_compressed(root / "paired.npz", uids=ids, keys=keys, arms=ARMS, answers=y)
    write(
        root / "report.json",
        {
            "complete": True,
            "at": reader.now(),
            "design": DESIGN,
            "offline_only": True,
            "passed": primary["ci"][0] > 0 and primary["p"] < 0.05,
            "stats": stats,
            "readers": combine(keys, x, y, single),
            "exceptions": exceptions,
        },
    )
    print(primary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    report(a.out.resolve(), a.watch)
