"""Integrate every possible reveal order of the 128 added retrieval candidates."""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_cell_transfer import (
    banks,
    collect,
    read,
    reader,
    spread,
    video_interval,
    write,
)
from script_core.entry_path import curve

DESIGN = "bade7a36b2b4e4e42f6396a24c38a2cdc9db40833cde0508b09d8664573871a0"


def lv(root):
    data, sources = collect(root)
    for key, qs in data.items():
        d = sources[key]
        info = read(d / "sources.json")[key]
        path = (
            Path(read(d / "protocol.json")["source"])
            / "qa"
            / d.name
            / "shards/s0"
            / (key + ".retrieval.json")
        )
        assert reader.sha(path) == info["score_sha"]
        bank = read(path)
        t = np.array(info["grids"]["k192"])
        anchors = np.isin(t, info["grids"]["k64"])
        assert bank["uids"] == list(qs) and anchors.sum() == 64
        scores = np.asarray(bank["scores"])
        for u, v in zip(qs, scores, strict=True):
            assert (
                sorted(t[np.argsort(-v, kind="stable")[:16]].tolist())
                == qs[u]["selections"]["k192"]
            )
        labels = {
            u: r["bounds"]
            for u, r in read(d / "evaluation.json").items()
            if r["bounds"]
        }
        yield key, list(qs), scores, t, anchors, labels


def nlq(root):
    labels = {
        a["id"]: [a["lo"], a["hi"]]
        for a in read(ROOT / read(root / "design.json")["input"] / "matches.json")[
            "val"
        ]
    }
    fixed = spread(532, 56) + list(range(532, 540))
    for key, us, _, t, z in banks(root, False):
        anchors = np.isin(np.rint(t * 3).astype(int), fixed)
        assert anchors.sum() == 64
        yield key, us, z, t, anchors, labels


def compute(stream, prior):
    meta = {r["uid"]: r for r in prior["rows"]}
    seen = set()
    results = []
    for k, us, z, t, fixed, labels in stream:
        if len(us) < 2:
            continue
        order = np.argsort(-z, kind="stable")
        assert order.shape == (len(us), 192)
        for i, u in enumerate(us):
            if u not in labels:
                continue
            ref = meta[u]
            assert ref["clip"] == k and u not in seen
            seen.add(u)
            lo, hi = labels[u]
            good = (t >= lo) & (t < hi)
            assert ref["group"] == (
                "common" if good[fixed].any() else "added" if good.any() else "absent"
            )
            record = {"uid": u, "key": ref["key"], "group": ref["group"]}
            curves = []
            for o in order:
                p, g, l = curve(fixed[o], good[o])
                curves.append(np.stack((p, np.r_[0, g], np.r_[0, l])))
            own = curves.pop(i)
            for name, c in [("own", own), ("other", np.mean(curves, axis=0))]:
                assert (
                    abs(ref[name]["k64"] - c[0, 0]) < 1e-9
                    and abs(ref[name]["k192"] - c[0, -1]) < 1e-9
                )
                record[name] = c
            results.append(record)
    assert seen == set(meta)
    return results


def summary(rows):
    keys = [r["key"] for r in rows]
    a, b = [np.stack([r[m] for r in rows]) for m in ("own", "other")]
    out = {"n": len(keys), "videos": len(set(keys))}
    for name, X in [("own", a), ("other", b), ("matched_minus_other", a - b)]:
        hit, gain, loss = X.sum(axis=0)
        assert np.allclose(np.diff(hit), gain[1:] - loss[1:], atol=1e-9, rtol=0)
        s = {
            "hits": hit.tolist(),
            "gain": np.cumsum(gain).tolist(),
            "loss": np.cumsum(loss).tolist(),
        }
        v = X[:, 0]
        for key, d in [
            ("first", v[:, 64] - v[:, 0]),
            ("last", v[:, -1] - v[:, 64]),
            ("curvature", 2 * v[:, 64] - v[:, 0] - v[:, -1]),
        ]:
            test = video_interval(keys, 100 * d)
            del test["per_video_sum"]
            s[key] = test
        if name == "own":
            delta = v[:, -1] - v[:, 0]
            extra = X[:, 1].sum(1) - np.maximum(delta, 0)
            assert (
                np.allclose(extra, X[:, 2].sum(1) + np.minimum(delta, 0))
                and extra.min() > -1e-10
            )
            denom = gain.sum() + loss.sum()
            s.update(
                up=int((delta > 0).sum()),
                down=int((delta < 0).sum()),
                hidden_pairs=float(extra.sum()),
                hidden_share=float(2 * extra.sum() / denom) if denom else None,
            )
        out[name] = s
    return out


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    src = ROOT / read(root / "design.json")["prior"]
    spec = read(src / "design.json")
    prior = read(src / "report.json")
    assert prior["design"] == reader.sha(src / "design.json")
    result = {}
    for tag, stream in [
        ("lv", lv(ROOT / spec["source"])),
        ("nlq", nlq(ROOT / spec["nlq"])),
    ]:
        rows = compute(stream, prior[tag])
        groups = defaultdict(list)
        for r in rows:
            groups[r["group"]].append(r)
        groups["all"] = rows
        result[tag] = {k: summary(g) for k, g in groups.items()}
        np.savez_compressed(
            root / (tag + ".npz"),
            uids=[r["uid"] for r in rows],
            keys=[r["key"] for r in rows],
            groups=[r["group"] for r in rows],
            own=[r["own"] for r in rows],
            other=[r["other"] for r in rows],
        )
        print(tag, result[tag]["all"]["own"]["hidden_share"], flush=True)
    write(
        root / "report.json",
        {"at": reader.now(), "complete": True, "design": DESIGN, "stats": result},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
