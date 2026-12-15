"""Independent ridge fit, readout path reconstruction, and adaptive-control audit."""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.stats import entropy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_exchange_risk import (
    DESIGN,
    banks,
    kernels,
    lv_banks,
    lv_labels,
    read,
    reader,
    regularize,
    select,
    write,
)


def reconstruct(score, h):
    s = np.asarray(score, float)
    z = (s - s.mean()) / s.std()
    order = sorted(range(len(s)), key=lambda j: (-s[j], j))
    raw = order[:16]
    new = [j for j in h if j not in raw]
    remain = [j for j in raw if j not in h]
    common = set(raw) & set(h)
    n = len(new)
    paths = np.array(
        [sorted(common.union(remain[: n - i], new[:i])) for i in range(n + 1)]
    )
    desc = []
    ent = entropy(softmax(z), base=len(s))
    for j in range(n):
        left, right = map(set, paths[j : j + 2])
        row = [z[raw[-1]], max(z), ent, j / n, n / 16]
        for u in [next(iter(left - right)), next(iter(right - left))]:
            dist = abs(np.asarray(list(left & right)) - u)
            row.extend(
                [
                    z[u],
                    order.index(u) / 191,
                    min(dist.min(), 16),
                    np.count_nonzero(dist <= 1),
                    np.count_nonzero(dist <= 3),
                    max(z[np.flatnonzero(abs(np.arange(192) - u) == 1)]),
                ]
            )
        desc.append(row)
    return paths, np.asarray(desc).reshape(-1, 17)


def fit_again(tr, labels, model):
    data = []
    for k, us, keys, t, s in banks(tr, True):
        v, T = kernels(keys, t)
        H = select(s, regularize((v + T) / 2), [4.0])[:, 0]
        for u, row, h in zip(us, s, H, strict=True):
            p, x = reconstruct(row, h)
            if not len(x):
                continue
            a = labels[u]
            y = np.any((t[p] >= a["lo"]) & (t[p] < a["hi"]), 1).astype(int)
            data.append((x, np.diff(y), np.full(len(x), 1 / len(x))))
    X, Y, W = map(np.concatenate, zip(*data, strict=True))
    mean = np.average(X, weights=W, axis=0)
    scale = np.sqrt(np.average((X - mean) ** 2, weights=W, axis=0))
    assert (
        np.max(abs(mean - model["center"])) < 1e-10
        and np.max(abs(scale - model["scale"])) < 1e-10
    )
    Z = np.c_[np.ones(len(Y)), (X - mean) / scale]
    weights = np.sqrt(W)
    penalty = np.eye(Z.shape[1]) * np.sqrt(0.01 * sum(W))
    penalty[0, 0] = 0.0
    coef = np.linalg.lstsq(
        np.vstack([weights[:, None] * Z, penalty]),
        np.r_[weights * Y, np.zeros(len(penalty))],
        rcond=None,
    )[0]
    error = np.max(abs(coef - np.r_[model["bias"], model["coef"]]))
    assert error < 1e-11
    return coef, mean, scale, float(error)


def comparison(rows):
    """Under resampling, recompute the distribution of control prefixes per path size."""
    videos = sorted({r["key"] for r in rows})
    n = len(videos)
    draws = np.random.default_rng(1213).multinomial(n, [1 / n] * n, size=10000)
    weights = np.vstack([np.ones(n, dtype=int), draws])
    total = np.zeros(len(weights))
    cnt = np.zeros(len(weights))
    loo_sum, loo_n = 0.0, 0
    for m in sorted({len(r["hits"]) for r in rows}):
        hits = np.zeros((n, m))
        freq = np.zeros((n, m))
        correct = np.zeros(n)
        for r in rows:
            if len(r["hits"]) != m:
                continue
            i = videos.index(r["key"])
            hits[i] += r["hits"]
            freq[i, r["index"]["learned"]] += 1
            correct[i] += r["ok"]["learned"]
        mass = weights @ freq
        num = mass.sum(axis=1)
        expectation = ((weights @ hits) * mass).sum(axis=1) / np.maximum(1, num)
        total += weights @ correct - expectation
        cnt += num
        other = freq.sum(0) - freq
        support = other.sum(1) > 0
        loo_n += int(freq[support].sum())
        loo_sum += float(
            correct[support].sum()
            - ((hits * other).sum(1) / np.maximum(1, other.sum(1))).sum()
        )
    pp = 100 * total / cnt
    assert (
        abs(float(total[0]) - sum(r["ok"]["learned"] - r["permuted"] for r in rows))
        < 1e-9
    )
    return {
        "pp": float(pp[0]),
        "ci": np.quantile(pp[1:], [0.025, 0.975]).tolist(),
        "other_video_n": loo_n,
        "other_video_pp": 100 * loo_sum / loo_n,
    }


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    base = ROOT / read(root / "design.json")["base"]
    config = read(base / "design.json")
    tr, val, lv = [ROOT / config[k] for k in ("train", "val", "lv")]
    split = read(ROOT / read(val / "design.json")["input"] / "matches.json")
    model = read(root / "model.json")
    coef, mean, scale, err = fit_again(tr, {q["id"]: q for q in split["train"]}, model)
    stats = {"max_coefficient_error": err}
    for tag, stream in [("nlq", banks(val, False)), ("lv", lv_banks(lv))]:
        ranks = read(base / f"{tag}_readouts.json")
        data = read(root / f"{tag}_selection.json")
        rows = {r["uid"]: r for r in read(root / "report.json")[tag]["rows"]}
        labels = {r["id"]: r for r in split["val"]} if tag == "nlq" else lv_labels(lv)
        diff = 0.0
        seen = set()
        for k, us, _, t, s in stream:
            for u, row in zip(us, s, strict=True):
                p, x = reconstruct(row, ranks[u]["ranks"]["hybrid"][:16])
                assert p.tolist() == data[u]["steps"] and u not in seen
                seen.add(u)
                pred = coef[0] + ((x - mean) / scale) @ coef[1:]
                diff = max(
                    diff, float(np.max(abs(pred - data[u]["delta"]), initial=0.0))
                )
                j = int(np.r_[0.0, pred.cumsum()].argmax())
                assert j == data[u]["index"]["learned"]
                if u in rows:
                    a = labels[u]
                    assert k == a["clip"]
                    hits = np.any((t[p] >= a["lo"]) & (t[p] < a["hi"]), 1).astype(int)
                    assert (
                        hits.tolist() == rows[u]["hits"]
                        and hits[j] == rows[u]["ok"]["learned"]
                    )
        assert seen == set(data) and diff < 1e-11
        r = list(rows.values())
        stats[tag] = {
            "checked": len(seen),
            "max_delta_error": diff,
            "permutation": comparison(r),
            "earlier_stops": sum(
                a["index"]["learned"] < a["index"]["hybrid"] for a in r
            ),
            "intermediate_only": sum(
                max(a["hits"]) > max(a["hits"][0], a["hits"][-1]) for a in r
            ),
        }
    write(root / "checked.json", {"at": reader.now(), "complete": True, **stats})
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out.resolve())
