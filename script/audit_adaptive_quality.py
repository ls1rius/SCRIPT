"""Read-weighted and in-window coding error; verify original frame and key identities."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_double_grid import inputs
from script.replay_quality import ARMS, CLASSES, DESIGN, Key8, read, reader, write
from script_core.long_memory import load
from script_core.webp_grid import WebGrid


def examine(args):
    root, k, part, qs, web, prior, hashes = args
    old = Key8.restore((part / "banks" / k).read_bytes())
    n, t, imgs = load(
        Path(read(part / "protocol.json")["source"]) / "source" / (k + ".original"),
        True,
    )
    assert n == old.n and old.times() == t
    bw = WebGrid.restore((web / "banks" / k).read_bytes())
    idx = np.searchsorted(bw.times(), t)
    assert np.array_equal(np.array(bw.times())[idx], t)
    banks = {"jpeg": old}
    for a in ARMS:
        path = root / a / k
        assert reader.sha(path) == hashes[a]
        bank = CLASSES[a].restore(path.read_bytes())
        assert bank.times() == t and np.array_equal(bank.matrix(), old.matrix())
        banks[a] = bank
    x = old.matrix().astype(float)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    scores = x @ prior
    flags = {
        a: np.array([i in banks[a].extra for i in banks[a].base])
        for a in ["adaptive", "random"]
    }
    flags["offline"] = np.argsort(np.argsort(-scores, kind="stable")) < 64
    assert all(f.sum() == 64 for f in flags.values())
    diff = {a: [] for a in [*banks, "web192"]}
    for i, orig in enumerate(imgs):
        base = np.asarray(orig, dtype=np.float64)
        small = np.asarray(bw.image(int(idx[i])))
        diff["web192"].append(float(np.mean((base - small) ** 2)))
        for a, b in banks.items():
            rgb = np.asarray(b.image(i))
            if a in flags and not flags[a][i]:
                assert np.array_equal(small, rgb)
            if a == "adaptive":
                candidate = rgb
            if a == "random" and flags[a][i] == flags["adaptive"][i]:
                assert np.array_equal(candidate, rgb)
            diff[a].append(float(np.mean((base - rgb) ** 2)))
    gold = read(Path(read(part / "protocol.json")["old"]) / "evaluation.json")
    rows = {}
    for u, q in qs.items():
        pos = np.searchsorted(t, q["selections"]["low192"])
        assert np.array_equal(np.array(t)[pos], q["selections"]["low192"])
        bounds = gold[u]["bounds"]
        rows[u] = {
            "pos": pos.tolist(),
            "inside": [int(j) for j in pos if bounds and bounds[0] <= t[j] < bounds[1]],
        }
    return k, {
        "flags": {a: v.tolist() for a, v in flags.items()},
        "mse": diff,
        "rows": rows,
    }


def metrics(records, scope):
    result = {}
    for field in ["flags", "mse"]:
        values = []
        for r in records.values():
            items = r[field]
            ix = (
                np.arange(192)
                if scope == "all"
                else np.array([i for q in r["rows"].values() for i in q[scope]], int)
            )
            values.append(np.stack(list(items.values()))[:, ix])
        x = np.concatenate(values, axis=1)
        result["n"] = x.shape[1]
        result[field] = {
            a: float(v) for a, v in zip(items, x.mean(axis=1), strict=True)
        }
    result["psnr"] = {
        a: float(10 * np.log10(255**2 / m)) for a, m in result["mse"].items()
    }
    return result


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    src = (ROOT / spec["source"]).resolve()
    web = (ROOT / spec["web"]).resolve()
    replay = read(root / "replay.json")
    assert replay["complete"] and reader.sha(root / "prior.npy") == replay["prior"]
    prior = np.load(root / "prior.npy")
    jobs = [
        (root, k, part, qs, web, prior, replay["records"][k]["hashes"])
        for k, (_, part, qs) in inputs(src).items()
    ]
    with ProcessPoolExecutor(6) as pool:
        records = dict(pool.map(examine, jobs))
    res = {scope: metrics(records, scope) for scope in ("all", "pos", "inside")}
    assert (
        len(records) == 83 and res["all"]["n"] == 15936 and res["pos"]["n"] == 1096 * 16
    )
    assert (
        sum(bool(q["inside"]) for r in records.values() for q in r["rows"].values())
        == 428
    )
    print(res, flush=True)
    write(
        root / "fidelity.json",
        {"at": reader.now(), "complete": True, **res, "records": records},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
