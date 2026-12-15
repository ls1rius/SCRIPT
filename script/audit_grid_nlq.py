"""Check the NLQ 128 vs 192 dip on source-disjoint cached training videos."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_entry_path import banks, read, reader, spread, video_interval, write
from script_core.entry_path import curve

DESIGN = "28a1e8bba03e5d9e699ee2631b372ef2e20af911c69f0f3b0e77a955100b552c"
CAPS = (64, 96, 128, 160, 192)


def coverage(t, width):
    if not 0 < width < 180:
        raise ValueError("invalid width")
    gaps = np.diff(np.sort(t), axis=-1, prepend=0, append=180)
    return 1 - np.maximum(0, gaps - width).sum(-1) / (180 - width)


def check(src, labels, training):
    rows = []
    masks = []
    for cap in CAPS:
        # Explicit chronological grid. No slicing a score-ordered full list.
        masks.append(spread(532, cap - 8) + list(range(532, 540)))
    for k, us, _, t, z in banks(src, training):
        assert np.array_equal(t, np.asarray(masks[-1]) / 3)
        orders = []
        for m in masks:
            idx = np.searchsorted(masks[-1], m)
            assert np.array_equal(t[idx], np.array(m) / 3)
            orders.append(idx[np.argsort(-z[:, idx], kind="stable")[:, :16]])
        selected = t[np.stack(orders, axis=1)]
        fixed = np.isin(masks[-1], masks[0])
        rankings = np.argsort(-z, axis=1, kind="stable")
        for i, u in enumerate(us):
            g = labels[u]
            assert g["clip"] == k
            a, b = g["lo"], g["hi"]
            hits = ((selected >= a) & (selected < b)).any(2).astype(float)
            cov = coverage(selected, b - a)
            good = (t >= a) & (t < b)
            expected = np.array([curve(fixed[o], good[o])[0][64] for o in rankings])[
                :, None
            ]
            row = {"uid": u, "key": g["video"], "clip": k}
            for kind, arr in [("hit", hits), ("geometry", cov), ("random", expected)]:
                row[kind] = arr[i].tolist()
                if len(us) > 1:
                    row[kind + "_other"] = np.delete(arr, i, axis=0).mean(0).tolist()
            rows.append(row)
    assert len(rows) == len(labels) == len({r["uid"] for r in rows})
    return rows


def stats(rows):
    keys = [r["key"] for r in rows]

    def iv(d):
        s = video_interval(keys, d * 100)
        del s["per_video_sum"]
        return s

    res = {
        "n": len(keys),
        "videos": len(set(keys)),
        "clips": len({r["clip"] for r in rows}),
    }
    values = {m: np.array([r[m] for r in rows]) for m in ("hit", "geometry", "random")}
    groups = {"own": values}
    if all("hit_other" in r for r in rows):
        other = {m: np.array([r[m + "_other"] for r in rows]) for m in values}
        groups.update(other=other, paired={m: a - other[m] for m, a in values.items()})
    for tag, data in groups.items():
        h, g, v = data["hit"], data["geometry"], data["random"][:, 0]
        d = h[:, 2] - h[:, 4]
        geometry = g[:, 2] - g[:, 4]
        res[tag] = {
            "hits": h.sum(0).tolist(),
            "expected_placement": g.sum(0).tolist(),
            "random128": float(v.sum()),
            "main": iv(d),
            "geometry": iv(geometry),
            "net_geometry": iv(d - geometry),
            "first": iv(h[:, 2] - h[:, 0]),
            "curvature": iv(d + h[:, 2] - h[:, 0]),
            "vs_random": iv(h[:, 2] - v),
        }
    return res


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    base = ROOT / spec["train"]
    src = read(base / "design.json")
    splits = read(ROOT / src["source"] / "matches.json")
    for k in ["video", "id", "clip"]:
        assert not {r[k] for r in splits["train"]} & {r[k] for r in splits["val"]}
    report = {}
    for name, folder in [("val", ROOT / src["val"]), ("train", base)]:
        data = check(folder, {q["id"]: q for q in splits[name]}, name == "train")
        donors = [r for r in data if "hit_other" in r]
        result = stats(donors)
        report[name] = {"matched": result, "all": stats(data), "rows": data}
        print(name, result["n"], result["own"]["hits"], result["paired"]["main"])
        if name == "val":
            with np.load(ROOT / spec["validation"] / "nlq.npz") as v:
                prior = {
                    u: (x[::32], y[::32])
                    for u, x, y in zip(v["uids"], v["own"], v["other"], strict=True)
                }
            for r in donors:
                assert np.allclose([r["hit"], r["hit_other"]], prior.pop(r["uid"]))
            assert not prior and len(donors) == 429
        else:
            assert len(data) == 1067
    passed = all(
        report["train"]["matched"][m]["main"]["ci"][0] > 0 for m in ["own", "paired"]
    )
    write(
        root / "report.json",
        {"at": reader.now(), "passed": passed, "caps": CAPS, **report},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
