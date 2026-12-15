"""Post hoc attribution by equality of the two actual untimed inputs."""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_luma_write_qa import ARMS, inputs, reader, read, write, credit


def run(root, mode):
    old, _, _, _, meta = inputs(root)
    source = old if mode == "rank" else root
    arms = list("LUR") if mode == "rank" else ARMS
    pairs = (
        [("L", "U"), ("L", "R")]
        if mode == "rank"
        else [("PL", "DL"), ("PL", "FL"), ("PU", "DU"), ("PU", "FU"), ("PL", "PU")]
    )
    d = source / "7b"
    assert read(d / "control/queue_status.json")["state"] == "complete"
    assert read(source / "checked.json")["sha"] == reader.sha(source / "report.json")
    reader.clean.verify(d)
    reports = read(source / "report.json")
    scores = {r["uid"]: r["pair"] for r in reports["rows"]}
    jobs = read(d / "cases.json")
    rows = []
    for u, q in meta.items():
        assert q["answer_a"] != q["answer_b"]
        images = []
        logits = []
        for b in "AB":
            k = u + "_" + b
            c = jobs[k]
            assert (
                c["question"] == q["question"]
                and c["options"] == q["options"]
                and c["untimed"] == arms
            )
            pixels = np.load(d / "frames" / (k + ".npy"))
            images.append({a: pixels[c["arms"][a]] for a in arms})
            logits.append(read(d / "shards/s0" / (k + ".json")))
        same = {}
        drift = []
        for a in arms:
            x, y = [v[a]["raw"] for v in logits]
            same[a] = np.array_equal(images[0][a], images[1][a])
            if same[a] and x != y:
                drift.append(a)
            pair = credit(x, ord(q["answer_a"]) - 65) * credit(
                y, ord(q["answer_b"]) - 65
            )
            assert abs(float(pair.mean()) - scores[u][a]) < 1e-10
            if same[a] and x == y:
                assert not pair.any()
        rows.append(dict(uid=u, task=q["task"], same=same, drift=drift))
    groups = {}
    for task in ("HSR", "EOR"):
        subset = [r for r in rows if r["task"] == task]
        stats = {}
        for a, b in pairs:
            groupset = {}
            for r in subset:
                k = (
                    ("same" if r["same"][a] else "diff")
                    + "_"
                    + ("same" if r["same"][b] else "diff")
                )
                g = groupset.setdefault(k, dict(n=0, first=0.0, second=0.0, net=0.0))
                s = scores[r["uid"]]
                g["n"] += 1
                g["first"] += s[a]
                g["second"] += s[b]
                g["net"] += s[a] - s[b]
            totals = reports["stats"][task]["totals"]
            assert (
                abs(sum(g["net"] for g in groupset.values()) - (totals[a] - totals[b]))
                < 1e-8
            )
            stats[a + "-" + b] = groupset
            print(task, a, b, {k: (g["n"], g["net"]) for k, g in groupset.items()})
        groups[task] = stats
    print("unequal logits on identical images", sum(len(r["drift"]) for r in rows))
    write(
        root / ("collisions_" + mode + ".json"),
        dict(sha=reader.sha(source / "report.json"), groups=groups, rows=rows),
    )


if __name__ == "__main__":
    assert sys.argv[2] in ("rank", "write")
    run(Path(sys.argv[1]), sys.argv[2])
