"""Independent score checks and paired breakdowns after all 60 pairs complete."""

import json
import sys
from pathlib import Path

import numpy as np


def verify(root):
    rows = {
        r["pair_id"]: r
        for r in map(json.loads, (root / "meta/data.jsonl").read_text().splitlines())
    }
    cases = json.loads((root / "cases.json").read_text())
    ids = json.loads((root / "pilot.json").read_text())
    metrics = json.loads((root / "report.json").read_text())["metrics"]
    coverage = json.loads((root / "coverage.json").read_text())["by_branch"]
    groups = {}
    for i in ids:
        a, b = (cases[i + "_" + j] for j in "AB")
        assert (
            a["question"] == b["question"]
            and a["options"] == b["options"]
            and a["times"] == b["times"]
        )
        assert rows[i]["answer_a"] != rows[i]["answer_b"]
        latest = [
            np.load(root / "frames" / f"{i}_{j}.npy", mmap_mode="r")[-16:] for j in "AB"
        ]
        assert np.array_equal(*latest)
        branches = {
            j: json.loads((root / "shards/s0" / f"{i}_{j}.json").read_text())
            for j in "AB"
        }
        for j in "AB":
            assert max(cases[i + "_" + j]["times"]) < rows[i]["t_query"]
            for k in metrics:
                scores = branches[j][k]
                assert len(scores["normalized"]) == len(a["options"])
                assert np.isclose(sum(np.exp(scores["normalized"])), 1)
                assert scores["image_tokens"] == 84 * (32 if k == "spread32" else 16)
        correct = {}
        same = {}
        for k in metrics:
            answers = ["ABCDEF"[np.argmax(branches[j][k]["normalized"])] for j in "AB"]
            same[k] = answers[0] == answers[1]
            correct[k] = answers == [rows[i]["answer_a"], rows[i]["answer_b"]]
        assert same["recent16"]

        def covered(arm, i=i):
            return all(coverage[i + "_" + j][arm] for j in "AB")

        category = (
            "originally_covered"
            if covered("spread16")
            else "recovered_coverage"
            if covered("oracle16")
            else "uncovered"
        )
        for g in ("all", rows[i]["task"], category):
            group = groups.setdefault(
                g,
                {
                    "pairs": 0,
                    "both_correct": dict.fromkeys(metrics, 0),
                    "same_answer": dict.fromkeys(metrics, 0),
                },
            )
            group["pairs"] += 1
            for k in metrics:
                group["both_correct"][k] += int(correct[k])
                group["same_answer"][k] += int(same[k])
    for k, v in metrics.items():
        assert groups["all"]["both_correct"][k] == v["pairs"]
        assert groups["all"]["same_answer"][k] == v["same"]
    (root / "qa_checks.json").write_text(json.dumps(groups, indent=2))
    for group, value in groups.items():
        print(group, value["pairs"], value["both_correct"])


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
