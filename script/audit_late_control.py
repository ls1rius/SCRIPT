"""Report every tried discount on the two previously scored TwinPast sets."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_late_control import metrics, outcomes, read, reader, write


def extract(path, ids, meta):
    assert read(path / "pilot.json") == ids and read(path / "report.json")["complete"]
    cases = read(path / "cases.json")
    records = []
    for i in ids:
        q = meta[i]
        scores = []
        for b in "AB":
            uid = i + "_" + b
            c = cases[uid]
            assert c["question"] == q["question"] and c["options"] == q["options"]
            assert c["arms"]["first8"] + c["arms"]["last8"] == c["arms"]["spread16"]
            x = read(path / "shards/s0" / (uid + ".json"))
            for k in ["first8", "last8", "spread16"]:
                assert (
                    k not in c.get("untimed", [])
                    and c["clock"].get(k, c["arms"][k]) == c["arms"][k]
                )
                assert x[k]["image_tokens"] == (1344 if k == "spread16" else 672)
            scores.append(
                {k: np.asarray(x[k]["raw"]) for k in ["first8", "last8", "spread16"]}
            )
        records.append(outcomes(i, scores, q))
    return records


def main(a):
    cohort = read(a.origin / "cohort.json")
    data = a.origin / "fresh/meta/data.jsonl"
    assert reader.sha(data) == cohort["source_sha"]
    meta = {q["pair_id"]: q for q in map(json.loads, data.read_text().splitlines())}
    report = {}
    for key, dev, test in [
        ("7b", a.dev, a.rep / "order"),
        ("32b", a.large, a.rep / "order32"),
    ]:
        x = extract(dev, cohort["dev"], meta)
        y = extract(test, cohort["replica"], meta)
        z = metrics(x + y)
        print(key, z)
        report[key] = {
            "dev": metrics(x),
            "replica": metrics(y),
            "pooled": z,
            "sources": [str(dev), str(test)],
            "rows": x + y,
        }
    write(a.out / "prior.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["origin", "dev", "large", "rep", "out"]:
        p.add_argument("--" + name, required=True, type=Path)
    main(p.parse_args())
