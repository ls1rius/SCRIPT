"""Post-hoc evidence alignment diagnosis. No selection or score adjustment."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_online_pilot import read, write


def split(base, auto):
    root = Path(base["source"])
    rows = {
        r["pair_id"]: r
        for r in map(json.loads, (root / "meta/data.jsonl").read_text().splitlines())
    }
    hist = auto["f1"]["counts_by_pair"]
    n = base["rotations"]
    assert len(hist) == n == base["pairs"]
    groups = defaultdict(list)
    for uid, entry in base["counts_by_pair"].items():
        labels = rows[uid]
        spans = labels["evidence_intervals"]
        started = sum(any(a == 0 for a, b in spans[side]) for side in "AB")
        result = {arm: values["changed_coverage"] for arm, values in entry.items()}
        result["detected"] = hist[uid]["detected"]["common_coverage"]
        result["reversed_lengths"] = hist[uid]["reversed_lengths"]["common_coverage"]
        groups["all"].append(result)
        groups["starts_both" if started == 2 else "other"].append(result)
        groups["n_start_" + str(started)].append(result)
        groups[labels["task"]].append(result)
    res = {}
    for name, data in groups.items():
        res[name] = {
            "pairs": len(data),
            **{arm: sum(item[arm] for item in data) / n for arm in data[0]},
        }
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    root = p.parse_args().root.resolve()
    out = {}
    for key in ["dev", "test"]:
        out[key] = split(
            read(root / f"stream_{key}.json"), read(root / f"cuts_{key}.json")
        )
        print(
            key,
            {
                g: {a: round(v, 3) for a, v in r.items()}
                for g, r in out[key].items()
                if g in ["starts_both", "other", "n_start_0"]
            },
        )
    write(root / "alignment.json", out)
