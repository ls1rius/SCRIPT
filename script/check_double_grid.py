"""Independent rank reconstruction and RGB distortion against the shared input packets."""

import argparse
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_double_grid import DoubleGrid, Key8, read, reader, write
from script_core.clock_query import target
from script_core.long_memory import load


def measure(args):
    src, folder, k, part = args
    old = Key8.restore((src / "gpu/shards/s0" / (k + ".key8")).read_bytes())
    new = DoubleGrid.restore((folder / (k + ".bin")).read_bytes())
    n, t, img = load(src / "gpu/source" / (k + ".original"), True)
    assert n == old.n == new.n and t == old.times()
    cols = new.times()
    ii = np.searchsorted(cols, t)
    assert np.array_equal(np.array(cols)[ii], t)
    assert np.array_equal(new.matrix()[ii], old.matrix())
    assert (
        4 + 2730 * 384 == len(new.storage) <= 2**20
        and 4 + 5461 * 192 == len(old.storage) <= 2**20
    )
    err = np.zeros((2, 192))
    lengths = []
    for a, (bank, indices, width) in enumerate(
        [(old, range(192), 5461), (new, ii, 2730)]
    ):
        lengths.append(
            [struct.unpack_from("<I", bank.storage, 8 + i * width)[0] for i in indices]
        )
        for j, i in enumerate(indices):
            rgb = np.asarray(img[j], dtype=float)
            err[a, j] = np.mean((rgb - np.asarray(bank.image(i))) ** 2)
    values = read(folder / (k + ".json"))
    gold = read(Path(read(part / "protocol.json")["old"]) / "evaluation.json")
    rows = {}
    for uid, v in zip(values["uids"], values["scores"], strict=True):
        if target(read(src / "gpu/queries.json")[k][uid]) is not None:
            continue
        sel = {}
        hits = {}
        bounds = gold[uid]["bounds"]
        for name, index in [("192", ii), ("384", np.arange(384))]:
            scores = np.array(v)[index]
            times = np.array(cols)[index]
            positions = np.argsort(-scores, kind="stable")[:16]
            sel["low" + name] = sorted(times[positions].tolist())
            if bounds:
                mask = (times >= bounds[0]) & (times < bounds[1])
                hits["stored" + name] = int(mask.any())
                hits["read" + name] = int(mask[positions].any())
        rows[uid] = (sel, hits)
    return rows, err, lengths


def check(root):
    src = (ROOT / read(root / "design.json")["source"]).resolve()
    parts = {
        k: part for part in src.glob("part-*") for k in read(part / "queries.json")
    }
    cases = [
        (src, g / "shards/s0", k, parts[k])
        for g in root.glob("gpu-*")
        for k in read(g / "queries.json")
    ]
    loc = {r["uid"]: r["ok"] for r in read(root / "localization.json")["rows"]}
    choices = {
        u: q["selections"]
        for g in root.glob("qa-*")
        for qs in read(g / "queries.json").values()
        for u, q in qs.items()
    }
    assert len(choices) == 1096 and len(loc) == 1089
    errors = []
    sizes = []
    with ProcessPoolExecutor(5) as pool:
        for rows, err, lengths in pool.map(measure, cases):
            for u, (sel, hits) in rows.items():
                assert choices.pop(u) == sel and loc.pop(u, {}) == hits
            errors.append(err)
            sizes.append(lengths)
    assert not choices and not loc
    mse = np.concatenate(errors, axis=1)
    assert mse.shape == (2, 15936)
    summary = {
        "at": reader.now(),
        "complete": True,
        "checked_selections": 1096,
        "checked_intervals": 1089,
        "rgb_count": mse.shape[1],
        "psnr_pooled_db": (10 * np.log10(255**2 / mse.mean(axis=1))).tolist(),
        "mean_jpeg_bytes": np.concatenate(sizes, axis=1).mean(axis=1).tolist(),
        "rgb_exact": (mse == 0).sum(axis=1).tolist(),
        "order": ["192", "384"],
    }
    write(root / "checked_localization.json", summary)
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    check(p.parse_args().out.resolve())
