"""Separate argmax stability of retrieval vs display perturbations from accuracy."""

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_codec_cross import checks, original, read, reader, scaled, write
from script.report_mid_ties import ORDERS

DESIGN = "d2bc2b1b0df5e03e9bda5f38805e766718e1bab32ab2b82f35cb8107e79a9c94"
FACTORS = {"selection": [(0, 2), (1, 3)], "display": [(0, 1), (2, 3)]}


def argmaxes(z):
    if z.ndim != 3 or z.shape[1:] != (4, 4) or not np.isfinite(z).all():
        raise ValueError("invalid score array")
    return np.stack(
        [order[np.argmax(z[:, :, order], axis=-1)] for order in ORDERS], axis=1
    )


def probability(z):
    mass = np.exp(z - z.max(-1, keepdims=True))
    return mass / mass.sum(-1, keepdims=True)


def js(p, q):
    mid = (p + q) / 2
    return ((p * np.log(p / mid) + q * np.log(q / mid)).sum(-1)) / 2


def switches(pred, gold, p):
    result = {}
    for factor, edges in FACTORS.items():
        diff = np.stack([pred[:, :, a] != pred[:, :, b] for a, b in edges], -1)
        ok = pred == gold[:, None, None]
        delta = np.stack([ok[:, :, a].astype(int) - ok[:, :, b] for a, b in edges], -1)
        assert np.all(abs(delta) <= diff)
        distance = np.stack([js(p[:, a], p[:, b]) for a, b in edges], axis=1)
        result[factor] = (diff.sum(-1), delta, distance)
    return result


def analyze(keys, z, gold, correct, expected):
    pred = argmaxes(z)
    assert np.array_equal(pred == gold[:, None, None], correct)
    out = {}
    vals = switches(pred, gold, probability(z))
    for name, (v, d, j) in vals.items():
        passed = int((d[:, 0] == 1).sum())
        failed = int((d[:, 0] == -1).sum())
        wrong = int(v[:, 0].sum()) - passed - failed
        assert wrong >= 0
        net = expected["tests"][name]["bf16"]["net"]
        assert net * 2 == passed - failed
        out[name] = {
            "comparisons": 2 * len(keys),
            "wrong_to_right": passed,
            "right_to_wrong": failed,
            "wrong_to_wrong": wrong,
            "js_nats": float(j.mean()),
            "by_edge_pp": [],
        }
    for name, v in [
        ("selection", vals["selection"][0]),
        ("display", vals["display"][0]),
        ("selection_minus_display", vals["selection"][0] - vals["display"][0]),
    ]:
        stats = scaled(keys, v[:, 0])
        signed = v.mean(0) * 50
        entry = out.setdefault(name, {})
        entry.update(
            bf16=stats,
            range_pp=[float(signed.min()), float(signed.max())],
            mean_pp=float(signed.mean()),
        )
        if name in FACTORS:
            entry["by_edge_pp"] = [
                100 * float((pred[:, 0, l] != pred[:, 0, r]).mean())
                for l, r in FACTORS[name]
            ]
    return out


def run(root, src, mode):
    eq, f, meta = checks(src, mode)
    old = read(src / (mode + "_report.json"))
    assert old["complete"] and old["design"] == reader.sha(src / "design.json")
    refs = {r["uid"]: r for r in read(eq / (mode + "_report.json"))["rows"]}
    with np.load(src / (mode + "_correct.npz")) as p:
        uids, keys, ok = p["uids"].tolist(), p["keys"].tolist(), p["correct"]
    assert list(meta) == uids and len(uids) == len(refs) == 1274
    score = []
    overlap = defaultdict(lambda: [[], []])
    for uid, key in zip(uids, keys, strict=True):
        i, k, base, link = meta[uid]
        assert k == key == refs[uid]["key"]
        file = uid + ".json"
        hh = read(base / "shards/s0" / file) if mode == "32b" else original(link, uid)
        ll = read(eq / f"{mode}-{i}/shards/s0" / file)
        hl, lh = [read(f / (a + "_" + file)) for a in ["HL", "LH"]]
        row = []
        for j, (arm, h, l) in enumerate(
            [("own", "matched", "compact"), ("donor", "rotated", "donor_compact")]
        ):
            vals = [hh[h], hl[arm], lh[arm], ll[l]]
            ts = [v["presentation"] for v in vals]
            assert ts[0] == ts[1] and ts[2] == ts[3]
            overlap[k][j].append(len(set(ts[0]) & set(ts[2])))
            if ts[0] == ts[2]:
                for a, b in [(0, 2), (1, 3)]:
                    assert vals[a]["raw"] == vals[b]["raw"]
            row.append([v["raw"] for v in vals])
        score.append(row)
    same = []
    for x, y in overlap.values():
        assert sorted(x) == sorted(y)
        same.extend(x)
    z = np.array(score, float)
    gold = np.array([refs[u]["gold"] for u in uids])
    summary = {
        a: analyze(keys, z[:, j], gold, ok[:, :24, j], old["stats"][a])
        for j, a in enumerate(["own", "donor"])
    }
    write(
        root / (mode + "_report.json"),
        {
            "at": reader.now(),
            "complete": True,
            "design": DESIGN,
            "stats": summary,
            "shared_hist": np.bincount(same, minlength=17).tolist(),
            "mean_shared": float(np.mean(same)),
        },
    )
    print(mode, summary["own"]["selection_minus_display"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["7b", "32b"], required=True)
    a = p.parse_args()
    folder = a.out.resolve()
    assert reader.sha(folder / "design.json") == DESIGN
    spec = read(folder / "design.json")
    src = ROOT / spec["source"]
    assert reader.sha(src / "design.json") == spec["sha"]
    while not (src / (a.mode + "_report.json")).exists():
        if read(src / a.mode / "control/queue_status.json")["state"] == "failed":
            raise RuntimeError(a.mode)
        time.sleep(15)
    run(folder, src, a.mode)
