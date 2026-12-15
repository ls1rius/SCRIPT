"""Secondary exact sign-flip diagnostic by video for integer paired net counts."""

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_online_pilot import read, write


def sign_flip(deltas):
    # Convolution of symmetric two-point distributions; exact even with ties.
    distribution = Counter({0: 1})
    for d in deltas:
        if not d:
            continue
        new = Counter()
        for margin, count in distribution.items():
            new[margin + d] += count
            new[margin - d] += count
        distribution = new
    observed = abs(sum(deltas))
    return sum(n for x, n in distribution.items() if abs(x) >= observed) / sum(
        distribution.values()
    )


def check(rows, a, b):
    net = Counter()
    groups = Counter()
    for r in rows:
        if not (a in r["ok"] and b in r["ok"]):
            continue
        key = r["key"]
        net[key] += int(r["ok"][a]) - int(r["ok"][b])
        groups[key] += 1
    values = list(net.values())
    total = sum(values)
    n = sum(groups.values())
    leave_one = [
        100 * (total - v) / (n - groups[key])
        for key, v in net.items()
        if n > groups[key]
    ]
    return {
        "arm": a,
        "ref": b,
        "videos": len(net),
        "questions": n,
        "net": total,
        "positive": sum(x > 0 for x in values),
        "negative": sum(x < 0 for x in values),
        "zero": sum(x == 0 for x in values),
        "video_sign_flip_p": sign_flip(values),
        "omit_one_range_pp": [min(leave_one), max(leave_one)] if leave_one else None,
        "net_by_video": net,
    }


def audit(path):
    result = read(path)
    analyses = []
    for pair in result["comparisons"]:
        r = check(result["rows"], pair["arm"], pair["ref"])
        assert (
            r["videos"] == pair["videos"]
            and r["questions"] == pair["n"]
            and r["net"] == pair["net"]
        )
        analyses.append(r)
    return analyses


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    results = audit(args.report)
    write(args.out, results)
    for x in results:
        print(
            x["arm"],
            x["ref"],
            x["positive"],
            x["negative"],
            x["zero"],
            x["video_sign_flip_p"],
            x["omit_one_range_pp"],
        )
