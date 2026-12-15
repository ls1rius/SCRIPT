"""Do the two readers benefit from compact matched frames on the same questions?"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_inverse_small import ARMS, FIELDS, read, reader, write
from script.report_mid_ties import inference

DESIGN = "515dc016ef3f2905ea3e6e6f6f03e63ddce83f03a9e9915ee31823febefddbf3"


def decompose(x):
    # Columns of x: two storage variants by two readers.
    x = np.asarray(x)
    if x.ndim != 3 or x.shape[1:] != (2, 2) or not set(np.unique(x)) <= {0, 1}:
        raise ValueError("expected binary paired answers")
    x = x.astype(int)
    d = x[:, 1] - x[:, 0]
    a, b = d.T
    joint = x[:, 1].prod(1) - x[:, 0].prod(1)
    both = np.where(a == b, a, 0)
    stable_right = a * (b == 0) * x[:, 0, 1] + b * (a == 0) * x[:, 0, 0]
    stable_wrong = a * (b == 0) * (1 - x[:, 0, 1]) + b * (a == 0) * (1 - x[:, 0, 0])
    assert np.array_equal(joint, both + stable_right)
    assert np.array_equal(a + b, 2 * both + stable_right + stable_wrong)
    table = np.zeros((3, 3), int)
    np.add.at(table, (a + 1, b + 1), 1)
    return table, {
        "joint": 2 * joint,
        "mean": a + b,
        "same": 2 * both,
        "other_right": stable_right,
        "other_wrong": stable_wrong,
    }


def scale(keys, x, denom):
    z = inference(keys, x)
    for k in ("net", "pp", "equal_video_pp"):
        z[k] /= denom
    for k in ("ci", "leave_one_range", "equal_ci"):
        z[k] = [v / denom for v in z[k]]
    return z


def summarize(keys, x):
    # x [question, assignment, storage, reader]
    if x.shape != (len(keys), 3, 2, 2):
        raise ValueError("assignment shape")
    raw = {}
    sections = []
    for j, name in enumerate(("own", "forward", "inverse")):
        matrix, terms = decompose(x[:, j])
        raw[name] = {
            "joint_correct": x[:, j].prod(2).sum(0).tolist(),
            "flips": matrix.tolist(),
        }
        sections.append(terms)
    tests = {}
    for term in sections[0]:
        a, b, c = [s[term] for s in sections]
        tests[term] = {
            "own": scale(keys, a, 2),
            "donors": scale(keys, b + c, 4),
            "interaction": scale(keys, 2 * a - b - c, 4),
        }
    return {"tables": raw, "tests": tests}


def run(root, watch=False):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    small, large = [ROOT / spec[k] for k in ("small", "large")]
    assert reader.sha(small / "design.json") == spec["small_sha"]
    assert reader.sha(large / "report.json") == spec["large_report"]
    while watch and not (small / "report.json").exists():
        if read(small / "7b/control/queue_status.json")["state"] == "failed":
            raise RuntimeError("reader failed")
        time.sleep(20)
    reports = [read(p / "report.json") for p in (small, large)]
    for d, v in zip((small, large), reports, strict=True):
        assert v["complete"] and v["design"] == reader.sha(d / "design.json")
    aligned = [{v["uid"]: v for v in z["rows"]} for z in reports]
    a, b = aligned
    assert a.keys() == b.keys() and len(a) == 1274
    ids = sorted(a)
    keys = [a[u]["key"] for u in ids]
    assert len(set(keys)) == 83 and keys == [b[u]["key"] for u in ids]
    results = {}
    for field in FIELDS:
        x = np.array(
            [[[v[u][field][t] for v in aligned] for t in ARMS] for u in ids], int
        )
        z = summarize(keys, x.reshape(len(keys), 3, 2, 2))
        for tag, old in (("own", "direct"), ("interaction", "average_interaction")):
            assert (
                z["tests"]["mean"][tag]["net"]
                == sum(v["stats"][field][old]["net"] for v in reports) / 2
            )
        results[field] = z
    main = results["ok"]["tests"]["joint"]["interaction"]
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "design": DESIGN,
            "small_report": reader.sha(small / "report.json"),
            "complete": True,
            "passed": main["ci"][0] > 0 and main["p"] < 0.05,
            "results": results,
        },
    )
    print(main, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    run(a.out.resolve(), a.watch)
