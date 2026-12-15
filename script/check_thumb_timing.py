"""Contrast matched version lifetimes and earliest surviving evidence at each ordinal."""

from pathlib import Path
import sys
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_thumbs import read, write, reader, inputs, ARMS
from script_core.twin_small import Small
from script.report_mid_ties import inference


def run(root):
    small, _, _ = inputs(root)
    d = read(root / "report.json")
    stats = {}
    for policy in "FAN":
        totals = Counter()
        keys = []
        deltas = []
        for r in d["rows"]:
            x = Small.restore((small / "states" / (r["key"] + "_P.bin")).read_bytes())
            starts = [i for i in range(r["n"]) if x.at(i)[3] == 1] + [r["n"]]
            a, b = [r["arms"][policy + t] for t in "VT"]
            val = 0
            for lo, hi in zip(starts, starts[1:]):
                ta, tb = [
                    next((i for i in z["sites"] if lo <= i < hi), hi) for z in (a, b)
                ]
                kind = (
                    "missing"
                    if ta == tb == hi
                    else (
                        "gain"
                        if tb == hi
                        else (
                            "loss"
                            if ta == hi
                            else (
                                "earlier" if ta < tb else "later" if ta > tb else "same"
                            )
                        )
                    )
                )
                totals[kind] += 1
                totals[kind + "_time"] += tb - ta
                val += tb - ta
                keys.extend([r["stem"]] * (hi - lo))
                deltas.extend(int(ta <= i) - int(tb <= i) for i in range(lo, hi))
            assert val == a["timed"] - b["timed"]
        test = inference(keys, np.array(deltas))
        stats[policy] = dict(counts=dict(totals), test=test)
        print(policy, totals, test["p"])
    write(root / "timing.json", dict(exploratory=True, stats=stats))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
