"""Orient the two archive selections by observed interval coverage after all inference."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_codec_cross import read, reader, scaled, write

DESIGN = "718e509b33a28d7535655f3f278077ef864f8236ea83845837f6d5a91f51758b"
CODES = ["missing", "neither", "low_only", "high_only", "both"]


def label(bounds, high, low):
    if not bounds:
        return -1
    a, b = bounds
    assert b > a
    return 2 * int(any(a <= t < b for t in high)) + int(any(a <= t < b for t in low))


def transitions(x, z):
    hh, hl, lh, ll = np.moveaxis(x, -1, 0)
    high = hh - lh
    low = hl - ll
    assert set(np.unique(z)) <= {1, 2}
    signs = np.where(z == 2, 1, -1)[:, None]
    return {
        "mean": signs * (high + low),
        "h": signs * 2 * high,
        "l": signs * 2 * low,
        "interaction": signs * 2 * (high - low),
    }


def table(keys, x, classes):
    rows = {}
    for i, tag in enumerate(CODES, -1):
        mask = classes == i
        cells = x[mask].sum(0)
        v = cells[0]
        rows[tag] = {
            "n": int(mask.sum()),
            "videos": len(set(keys[mask])),
            "bf16": v.tolist(),
            "fp": cells[-1].tolist(),
            "selection": float(v[0] + v[1] - v[2] - v[3]) / 2,
            "display": float(v[0] - v[1] + v[2] - v[3]) / 2,
        }
    selected = (classes == 1) | (classes == 2)
    stats = {}
    for tag, y in transitions(x[selected], classes[selected]).items():
        sums = y[:, :24].sum(0) / 2
        stats[tag] = {
            "bf16": scaled(keys[selected], y[:, 0]),
            "fp": scaled(keys[selected], y[:, -1]),
            "range": [float(sums.min()), float(sums.max())],
        }
    return {
        "counts": rows,
        "selected": int(selected.sum()),
        "videos": len(set(keys[selected])),
        "tests": stats,
    }


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    src = ROOT / spec["source"]
    loc = ROOT / spec["labels"]
    assert (
        reader.sha(src / "design.json") == spec["design_sha"]
        and reader.sha(loc) == spec["labels_sha"]
    )
    labels = {r["uid"]: r for r in read(loc)["rows"]}
    cases = read(src / "7b/queries.json")
    assert cases == read(src / "32b/queries.json")
    with np.load(src / "7b_correct.npz") as z:
        ids, keys = z["uids"], z["keys"]
    assert len(ids) == 1274 and set(ids) == labels.keys() and len(set(keys)) == 83
    classes = []
    for u, k in zip(ids, keys, strict=True):
        r = labels[u]
        assert r["key"] == k
        high = cases["L_" + k]["HL_" + u]
        low = cases["H_" + k]["LH_" + u]
        assert high["prompt"] == low["prompt"]
        row = []
        for arm, name in [("own", "k192"), ("donor", "rotated")]:
            code = label(r["interval"], high["views"][arm], low["views"][arm])
            if code >= 0:
                assert code // 2 == r["hits"][name]
            row.append(code)
        classes.append(row)
    classes = np.asarray(classes, int)
    assert (classes < 0).sum(0).tolist() == [12, 12]
    assert (classes % 2 * (classes >= 0)).sum(0).tolist() == [459, 280]
    return src, ids, keys, classes


def run(root):
    src, ids, keys, classes = inputs(root)
    data = {}
    for mode in ["7b", "32b"]:
        with np.load(src / (mode + "_correct.npz")) as z:
            assert np.array_equal(ids, z["uids"]) and np.array_equal(keys, z["keys"])
            data[mode] = z["correct"]
    data["difference"] = data["32b"] - data["7b"]
    reference = read(src / "report.json")
    assert reference["complete"]
    results = {}
    for mode, x in data.items():
        base = (
            reference["difference"]
            if mode == "difference"
            else reference["readers"][mode]
        )
        results[mode] = {}
        for j, tag in enumerate(["own", "donor"]):
            report = table(keys, x[:, :, j, :], classes[:, j])
            for eff in ["selection", "display"]:
                assert (
                    sum(r[eff] for r in report["counts"].values())
                    == base[tag]["tests"][eff]["bf16"]["net"]
                )
            results[mode][tag] = report
            print(mode, tag, report["selected"], report["tests"]["mean"]["bf16"]["net"])
    write(
        root / "report.json",
        {
            "complete": True,
            "design": DESIGN,
            "at": reader.now(),
            "by_reader": results,
            "classes": dict(zip(ids.tolist(), classes.tolist(), strict=True)),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
