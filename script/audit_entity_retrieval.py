"""Post hoc stratification using LVBench's own entity recognition tag."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_index_route import DESIGN, read, reader, stat, write
from script.report_missed_large import subgroup_diff


def stratify(keys, flags, delta):
    values = np.stack([delta, np.zeros_like(delta), np.zeros_like(delta)], axis=1)
    return {
        "tagged": stat(keys[flags], delta[flags]),
        "other": stat(keys[~flags], delta[~flags]),
        "difference": {
            k: v
            for k, v in subgroup_diff(keys, values, flags).items()
            if k not in ("single", "multiple")
        },
    }


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    metadata = ROOT / "workdirs/online-history-20261213-r1/lv.jsonl"
    assert (
        reader.sha(metadata)
        == "a3042f766f568d457e2a91a30cdcf32a886c5421226eefa98a006ffaae038d8f"
    )
    raw = [json.loads(line) for line in metadata.read_text().splitlines()]
    items = {str(r["uid"]): (v["key"], r) for v in raw for r in v["qa"]}
    assert len(items) == 1549
    plan = read(root / "7b/routes.json")
    for u, z in plan.items():
        k, r = items[u]
        assert k == z["key"] and r["question"].strip() == z["prompt"].strip(), u
    out = {}
    for m in ("7b", "32b"):
        result = read(root / (m + "_own.json"))
        p = root / (m + "_own.npz")
        assert result["matrix_sha"] == reader.sha(p)
        with np.load(p) as z:
            assert z["uids"].tolist() == sorted(plan)
            keys = z["keys"]
            er = np.array(
                [
                    "entity recognition" in items[u][1]["question_type"]
                    for u in z["uids"]
                ]
            )
            clock = z["clock"]
            data = {}
            for a, b in ("KH", "KS", "SH"):
                delta = z[a + "N"] - z[b + "N"]
                data[a + b] = stratify(keys, er, delta)
                data[a + b + "_other_time"] = stratify(
                    keys[~clock], er[~clock], delta[~clock]
                )
            data["counts"] = {
                "tagged": int(er.sum()),
                "other": int((~er).sum()),
                "clock_tagged": int((clock & er).sum()),
                "tagged_videos": len(set(keys[er])),
                "other_videos": len(set(keys[~er])),
            }
            data["totals"] = {
                t: [float(z[t + "N"][mask, :24].sum() / 24) for mask in (er, ~er)]
                for t in "HSK"
            }
            out[m] = data
            print(m, data["counts"], data["totals"])
            for tag in ["KH", "KS", "KH_other_time"]:
                print(
                    tag,
                    *[
                        [round(v, 3) for v in [q["pp"], *q["ci"], q["p"]]]
                        for q in [
                            data[tag][g]["mean_rule"] for g in ("tagged", "other")
                        ]
                    ],
                    data[tag]["difference"],
                )
    write(
        root / "entity.json",
        {
            "at": reader.now(),
            "design": DESIGN,
            "exploratory": True,
            "field": "entity recognition",
            "results": out,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
