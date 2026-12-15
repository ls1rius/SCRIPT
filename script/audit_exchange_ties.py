"""Exploratory robustness of the matched exchange to all shared letter priorities."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_codec_exchange import DESIGN, read, reader, write
from script.report_mid_ties import ORDERS, inference


def analyze(keys, correct):
    x = np.asarray(correct, int)
    assert x.shape == (len(keys), 25, 2, 4)
    assert set(np.unique(x)) <= {0, 1}
    # Disjoint contrast evaluation, independent of endpoint decomposition.
    delta = (x[:, :, :, 0] - x[:, :, :, 1] + x[:, :, :, 2] - x[:, :, :, 3]).sum(2)

    def calc(d, scale):
        r = inference(keys, d)
        for k in ("net", "pp", "equal_video_pp"):
            r[k] /= scale
        for k in ("ci", "leave_one_range", "equal_ci"):
            r[k] = [a / scale for a in r[k]]
        return r

    priorities = {
        "".join("ABCD"[j] for j in seq): calc(delta[:, i], 4)
        for i, seq in enumerate(ORDERS)
    }
    p = [r["p"] for r in priorities.values()]
    return {
        "priorities": priorities,
        "p_range": [min(p), max(p)],
        "clears": sum(r["p"] < 0.05 and r["ci"][0] > 0 for r in priorities.values()),
        "mean_rule": calc(delta[:, :24].sum(1), 96),
        "projected": calc(delta[:, -1], 4),
    }


def run(root, mode):
    assert reader.sha(root / "design.json") == DESIGN
    main = read(root / (mode + "_report.json"))
    assert main["design"] == DESIGN and main["complete"]
    meta = read(root / "selection.json")
    with np.load(root / (mode + "_correct.npz")) as d:
        assert d["uids"].tolist() == list(meta)
        assert d["keys"].tolist() == [z["key"] for z in meta.values()]
        z = analyze(d["keys"], d["correct"])
    expected = main["tests"]["specific"]
    assert (
        z["priorities"]["ABCD"] == expected["bf16"]
        and z["projected"] == expected["fp_ties"]
    )
    write(
        root / (mode + "_ties.json"),
        {
            "at": reader.now(),
            "exploratory": True,
            "design": DESIGN,
            "complete": True,
            **z,
        },
    )
    print(mode, z["p_range"], z["clears"], z["mean_rule"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["7b", "32b"], required=True)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    root = a.out.resolve()
    if a.watch:
        while not (root / (a.mode + "_report.json")).exists():
            if read(root / a.mode / "control/queue_status.json")["state"] == "failed":
                raise RuntimeError(a.mode)
            time.sleep(20)
    run(root, a.mode)
