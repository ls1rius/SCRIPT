"""Exploratory paired change in T-P across readers. Use one weight per video."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_exchange_ties import DESIGN, inference, read, reader, write


def difference(keys, a, b):
    def delta(x):
        x = np.asarray(x, int)
        if x.shape != (len(keys), 25, 2, 4) or not set(np.unique(x)) <= {0, 1}:
            raise ValueError("incorrect result matrix")
        return (x[:, :, :, ::2] - x[:, :, :, 1::2]).sum((2, 3))

    def stats(d, s):
        r = inference(keys, d)
        for k in ("net", "pp", "equal_video_pp"):
            r[k] /= s
        for k in ("ci", "leave_one_range", "equal_ci"):
            r[k] = [v / s for v in r[k]]
        return r

    diff = delta(b) - delta(a)
    return {
        "bf16": stats(diff[:, 0], 4),
        "projected": stats(diff[:, -1], 4),
        "mean_rule": stats(diff[:, :24].sum(1), 96),
    }


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    meta = read(root / "selection.json")
    keys = [v["key"] for v in meta.values()]
    scores = []
    refs = []
    source = {}
    for mode in ("7b", "32b"):
        path = root / (mode + "_correct.npz")
        source[mode] = reader.sha(path)
        with np.load(path) as d:
            assert d["uids"].tolist() == list(meta) and d["keys"].tolist() == keys
            scores.append(d["correct"])
        z = read(root / (mode + "_ties.json"))
        assert z["design"] == DESIGN and z["complete"]
        refs.append(
            {
                "bf16": z["priorities"]["ABCD"],
                "projected": z["projected"],
                "mean_rule": z["mean_rule"],
            }
        )
    r = difference(keys, *scores)
    for k, v in r.items():
        assert np.isclose(v["net"], refs[1][k]["net"] - refs[0][k]["net"])
    write(
        root / "paired_readers.json",
        {"design": DESIGN, "exploratory": True, "source": source, "32b_minus_7b": r},
    )
    print(r)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out.resolve())
