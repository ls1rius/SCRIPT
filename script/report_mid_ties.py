"""Independent raw-letter replay with exact video-level sign tests."""

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_mid_ties import DESIGN, build, original, read, reader, write

NAMES = ("small", "mid", "matched", "donor64", "rotated")
WEIGHTS = np.array([[0, -1, 1, 0, 0], [0, -1, 1, 1, -1]])
ORDERS = np.asarray(list(itertools.permutations(range(4))))


def exact_flip(delta):
    """Coefficients of product(1+x^abs(d)) count sign allocations."""
    poly = [1]
    for k in map(abs, delta):
        if k:
            poly = [a + b for a, b in zip(poly + [0] * k, [0] * k + poly, strict=True)]
    total = len(poly) - 1
    extreme = sum(
        v for i, v in enumerate(poly) if abs(total - 2 * i) >= abs(sum(delta))
    )
    return extreme / sum(poly)


def inference(keys, x):
    _, inv = np.unique(keys, return_inverse=True)
    n = np.bincount(inv)
    z = np.bincount(inv, weights=x)
    assert np.array_equal(z, z.astype(int))
    idx = np.random.default_rng(1213).integers(len(n), size=(10000, len(n)))
    boot = 100 * z[idx].sum(1) / n[idx].sum(1)
    drop = 100 * (z.sum() - z) / (n.sum() - n)
    return {
        "net": int(z.sum()),
        "pp": 100 * float(x.mean()),
        "ci": np.quantile(boot, [0.025, 0.975]).tolist(),
        "p": exact_flip(z.astype(int).tolist()),
        "positive_videos": int((z > 0).sum()),
        "negative_videos": int((z < 0).sum()),
        "leave_one_range": [float(drop.min()), float(drop.max())],
        "equal_video_pp": float(100 * (z / n).mean()),
        "equal_ci": np.quantile(100 * (z / n)[idx].mean(1), [0.025, 0.975]).tolist(),
    }


def choices(raw, projected, gold):
    x = np.asarray(raw)
    if x.shape != (4,) or not np.isfinite(x).all():
        raise ValueError("invalid letter scores")
    winners = x == x.max()
    pred = ORDERS[np.arange(24), winners[ORDERS].argmax(1)]
    if winners.sum() > 1:
        z = np.asarray(projected)
        if z.shape != (4,) or not np.isfinite(z).all():
            raise ValueError("projection required for tie")
        final = int(np.where(winners, z, -np.inf).argmax())
    else:
        final = int(x.argmax())
    return np.r_[pred == gold, final == gold].astype(int)


def describe(keys, x):
    out = {"bf16": x[:, 0].sum(0).tolist(), "fp_ties": x[:, -1].sum(0).tolist()}
    scores = x @ WEIGHTS.T
    for j, tag in enumerate(["late", "interaction"]):
        r = scores[:, :, j]
        nets = r[:, :24].sum(0)
        out[tag] = {
            "bf16": inference(keys, r[:, 0]),
            "fp_ties": inference(keys, r[:, -1]),
            "range": [int(nets.min()), int(nets.max())],
        }
    return out


def report(root):
    mid, parts, links, tasks, banks, first = build(root)
    d = root / "7b"
    reader.clean.verify(d)
    assert reader.sha(d / "design.json") == DESIGN
    assert (
        read(d / "queries.json") == tasks
        and read(d / "control/queue_status.json")["state"] == "complete"
    )
    out = d / "shards/s0"
    assert (
        read(out / "gate.json")["uid"] == first["uid"]
        and read(out / "progress.json")["completed"] == 228
    )
    for k, path in banks.items():
        assert (d / "banks" / k).resolve() == path
    scores = {"7b": [], "32b": []}
    uids = []
    keys = []
    replayed = []
    for i, (chunk, big) in enumerate(parts):
        for k, qs in chunk.items():
            labels = read(links[k][0] / "evaluation.json")
            for u, q in qs.items():
                name = u + ".json"
                gold = "ABCD".index(labels[u]["answer"])
                small = original(links[k], u)
                high = read(big / "shards/s0" / name)
                high.pop("middle_rev")
                if u in tasks.get(k, {}):
                    fresh = read(out / name)
                    assert list(fresh) == list(tasks[k][u]["views"])
                    for arm, r in fresh.items():
                        ref = small[arm]
                        assert (
                            ref["presentation"] == r["presentation"]
                            and ref["tokens"] == r["tokens"]
                        )
                        assert (
                            r["original"] == r["roundtrip"] and r["raw"] == ref["raw"]
                        )
                        replayed.append((u, arm))
                        small[arm] = r
                for mode, bank in [("7b", small), ("32b", high)]:
                    z = read(mid / f"{mode}-{i}" / "shards/s0" / name)
                    for arm in ("mid", "donor64"):
                        assert z[arm]["presentation"] == q["views"][arm]
                        bank[arm] = z[arm]
                    row = []
                    for arm in NAMES:
                        v = bank[arm]
                        assert v["image_tokens"] == 1344
                        if arm not in ("mid", "donor64"):
                            assert v["presentation"] == high[arm]["presentation"]
                        if "projected" in v:
                            assert v["original"] == v["roundtrip"]
                            assert np.array_equal(
                                np.array(v["original"]) == max(v["original"]),
                                np.array(v["raw"]) == max(v["raw"]),
                            )
                        row.append(choices(v["raw"], v.get("projected"), gold))
                    scores[mode].append(np.stack(row, axis=1))
                keys.append(k)
                uids.append(u)
    assert (
        len(set(keys)) == 83
        and len(uids) == len(set(uids)) == 1274
        and len(replayed) in (255, 256)
    )
    table = {m: np.stack(v) for m, v in scores.items()}
    table["difference"] = table["32b"] - table["7b"]
    stats = {k: describe(keys, x) for k, x in table.items()}
    old = read(mid / "report.json")
    for mode, s in stats.items():
        ref = (
            old["interactions"]
            if mode == "difference"
            else old["by_reader"][mode]["tests"]
        )
        for key in ["late", "interaction"]:
            a = s[key]["bf16"]
            assert (
                ref[key]["net"] == a["net"]
                and abs(ref[key]["video_sign_flip_p"] - a["p"]) < 1e-12
            )
            if mode != "difference":
                ties = ref[key]["ties"]
                assert [ties["min"], ties["max"]] == s[key]["range"]
    np.savez_compressed(root / "checked.npz", keys=keys, uids=uids, **table)
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "arms": NAMES,
            "replayed": len(replayed),
            "complete": True,
            "stats": stats,
        },
    )
    print(stats["32b"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    root = a.out.resolve()
    while a.watch:
        state = read(root / "7b/control/queue_status.json")["state"]
        if state == "failed":
            raise RuntimeError(state)
        if state == "complete":
            break
        time.sleep(10)
    report(root)
