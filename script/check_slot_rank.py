"""Verify gradients and all stored ranking decisions without rerunning optimization."""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.stats import zscore

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.fit_slot_rank import NLQ, banks, lv_banks, lv_labels, read, reader, write


def independent(keys, s):
    v = keys.astype(float)
    gram = v @ v.T
    lengths = np.sqrt(gram.diagonal())
    c = gram / np.outer(lengths, lengths)
    idx = np.arange(len(keys))
    near = [np.flatnonzero(abs(idx - i) == 1) for i in idx]
    far = np.array([np.lexsort((idx, -c[i], abs(idx - i) <= 2))[:8] for i in idx])
    context = zscore(
        np.array(
            [
                [
                    (c[i].sum() - c[i, i]) / 191,
                    c[i, near[i]].mean(),
                    c[i, far[i]].mean(),
                ]
                for i in idx
            ]
        ),
        axis=0,
    )
    z = zscore(s, axis=1)
    t = np.stack([z[:, a].mean(axis=1) for a in near], axis=1)
    return np.concatenate(
        (
            np.stack((z, z**2, t, z[:, far].mean(axis=-1)), axis=-1),
            np.broadcast_to(context, (*z.shape, 3)),
            z[..., None] * context,
        ),
        axis=-1,
    )


def validate_fit(base, labels, models):
    clips = {
        c["clip_uid"]: c
        for v in read(NLQ / "nlq_train.json")["videos"]
        for c in v["clips"]
    }
    xs, masks, alt, seen = [], [], [], set()
    for clip, ids, k, ts, s in banks(base, True):
        xs.append(independent(k, s))
        for uid in ids:
            g = labels[uid]
            assert uid not in seen and g["clip"] == clip
            seen.add(uid)
            masks.append((g["lo"] <= ts) & (ts < g["hi"]))
            ck, a, b = uid.split("/")
            ref = clips[ck]
            q = ref["annotations"][int(a)]["language_queries"][int(b)]
            offset = ref["video_start_sec"] - g["start"]
            alt.append(
                (q["clip_start_sec"] + offset <= ts) & (ts < q["clip_end_sec"] + offset)
            )
    assert seen == set(labels)
    assert (
        np.any(np.array(masks) != np.array(alt), axis=1).sum()
        == models["changed_targets"]
    )
    x = np.vstack(xs)
    out = {}
    for name, y in (("full", masks), ("reduced", masks), ("alternate", alt)):
        m = models[name]
        coef = np.array(m["coef"])
        active = np.any(y, axis=1)
        design = x[active, :, : len(coef)]
        y = np.array(y)[active]
        assert len(y) == m["n"]
        y = y / y.sum(1, keepdims=True)
        p = softmax(design @ coef, axis=1)
        gr = design.reshape(-1, len(coef)).T @ (p - y).ravel() / len(y) + 0.01 * coef
        assert (
            abs(-(np.log(p) * y).sum() / len(y) + 0.005 * (coef @ coef) - m["loss"])
            < 1e-9
        )
        out[name] = float(abs(gr).max())
        assert out[name] < 1e-6
    return out


def spaced(rank):
    blocked = set()
    chosen = []
    for i in rank:
        if i not in blocked:
            chosen.append(i)
            blocked.update(range(i - 2, i + 3))
            if len(chosen) == 16:
                return sorted(chosen)


def run(root):
    spec = read(root / "design.json")
    val = ROOT / spec["val"]
    lv = ROOT / spec["lv"]
    data = read(ROOT / read(val / "design.json")["input"] / "matches.json")
    train, dev = ({g["id"]: g for g in data[key]} for key in ("train", "val"))
    assert {q["video"] for q in train.values()}.isdisjoint(
        q["video"] for q in dev.values()
    )
    models = read(root / "model.json")
    report = read(root / "report.json")
    summary = {"gradient": validate_fit(ROOT / spec["train"], train, models)}
    for tag, stream, labels in [
        ("nlq", banks(val, False), dev),
        ("lv", lv_banks(lv), lv_labels(lv)),
    ]:
        pred = read(root / f"{tag}_readouts.json")
        info = report[tag]
        rows = {r["uid"]: r for r in info["rows"]}
        ids = set()
        for clip, us, k, ts, s in stream:
            x = independent(k, s)
            for i, u in enumerate(us):
                assert (
                    u not in ids
                    and pred[u]["clip"] == clip
                    and np.array_equal(ts, pred[u]["times"])
                )
                ids.add(u)
                scores = {"raw": s[i]}
                for a in ("full", "reduced", "alternate"):
                    w = np.array(models[a]["coef"])
                    scores[a] = x[i, :, : len(w)] @ w
                order = {
                    a: sorted(range(192), key=lambda j: -z[j])
                    for a, z in scores.items()
                }
                assert order == pred[u]["ranks"]
                nms = {a + "_nms": spaced(order[a]) for a in ("raw", "full")}
                assert nms == pred[u]["nms"]
                if u not in labels:
                    assert u not in rows
                    continue
                g = labels[u]
                r = rows[u]
                assert g["video"] == r["key"] and clip == g["clip"]
                pos = np.flatnonzero((ts >= g["lo"]) & (ts < g["hi"]))
                assert len(pos) == r["slots"]
                for a, v in order.items():
                    assert (
                        min([v.index(j) + 1 for j in pos], default=193) == r["first"][a]
                    )
                for a, v in {**order, **nms}.items():
                    assert bool(set(pos) & set(v[:16])) == r["ok"][a]
                assert (
                    sorted(order["full"][:16]) != sorted(order["alternate"][:16])
                ) == r["diff"]
        assert (
            ids == set(pred)
            and set(rows) == ids.intersection(labels)
            and len(rows) == info["n"]
        )
        assert {
            a: sum(r["ok"][a] for r in rows.values()) for a in info["counts"]
        } == info["counts"]
        assert info["clock_sensitivity"] == sum(r["diff"] for r in rows.values())
        summary[tag] = {"selections": len(ids), "evaluated": len(rows)}
    summary.update(
        complete=True, at=reader.now(), report_sha256=reader.sha(root / "report.json")
    )
    write(root / "checked.json", summary)
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
