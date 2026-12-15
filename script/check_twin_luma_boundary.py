"""Independent interval comparisons and direct equality of actual untimed twin inputs."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_luma_write_qa import inputs, reader, read, write, ARMS


def run(root):
    _, _, edge, _, meta = inputs(root)
    raw = read(edge / "records.json")
    result = read(root / "boundary.json")
    by_key = {r["k"]: r for r in result["rows"]}
    d = root / "7b"
    reader.clean.verify(d)
    cases = read(d / "cases.json")
    summary = {}
    for task in ["HSR", "EOR"]:
        out = {}
        for a in ARMS:
            dst = dict(
                n=0,
                identical=0,
                impossible=0,
                aligned=0,
                aligned_identical=0,
                sync_equal=0,
                sign_equal=0,
            )
            counts = [0] * 3
            for uid, q in meta.items():
                if q["task"] != task:
                    continue
                frames = []
                dst["n"] += 1
                for b in "AB":
                    k = uid + "_" + b
                    c = cases[k]
                    assert (
                        c["question"] == q["question"]
                        and c["options"] == q["options"]
                        and a in c["untimed"]
                    )
                    ix = c["arms"][a]
                    frames.append(
                        np.load(d / "frames" / (k + ".npy"), mmap_mode="r")[ix]
                    )
                    if not q["evidence_intervals"]:
                        continue
                    row = by_key[k]
                    times = [c["times"][j] for j in ix]
                    for z, pad in enumerate((0, 0.125, 0.25)):
                        hit = all(
                            any(lo - pad <= t <= hi + pad for t in times)
                            for lo, hi in q["evidence_intervals"][b]
                        )
                        assert hit == (row["distance"][a] <= pad)
                        counts[z] += int(hit)
                    if "max_bits" in row:
                        dst["sign_equal"] += int(row["max_bits"][a] == 0)
                        dst["sync_equal"] += int(
                            all(
                                raw[uid + "_A"]["fingerprints"][c["ordinals"][j]]
                                == raw[uid + "_B"]["fingerprints"][c["ordinals"][j]]
                                for j in ix
                            )
                        )
                identical = np.array_equal(*frames)
                dst["identical"] += int(identical)
                dst["impossible"] += int(identical and q["answer_a"] != q["answer_b"])
                if "max_bits" in by_key.get(uid + "_A", {}):
                    dst["aligned"] += 1
                    dst["aligned_identical"] += int(identical)
            assert counts == result["counts"][task][a]
            out[a] = dst
            print(task, a, *dst.values())
        summary[task] = out
    write(
        root / "boundary_check.json",
        dict(sha=reader.sha(root / "boundary.json"), stats=summary),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
