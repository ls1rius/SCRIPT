"""Evaluate event record retrieval without templates, query slots or image lookup."""

import argparse
import re
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from nltk.stem.porter import PorterStemmer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.collect_structured import NLQ, read, reader, write
from script.report_mid_ties import inference
from script_core.typed_log import append, decode

DESIGN = "fde56dd15020e72e3b3e97fe00a52292b91da88cca34ad79833fde5fc30e367c"
MODES = ("table", "raw", "zlib")
STOP = {
    "i",
    "a",
    "an",
    "at",
    "is",
    "it",
    "in",
    "or",
    "to",
    "of",
    "the",
    "from",
    "on",
    "did",
    "was",
    "do",
    "what",
    "where",
    "when",
    "how",
    "my",
    "with",
    "for",
    "and",
    "that",
    "were",
    "this",
    "have",
    "before",
    "after",
    "during",
}
STEM = PorterStemmer()


@lru_cache(maxsize=4096)
def words(text):
    return frozenset(
        STEM.stem(v) for v in re.findall("[a-z0-9]+", text.lower()) if v not in STOP
    )


def retrieve(records, query):
    q = words(query)
    results = {}
    n = len(records)
    for method in ("own", "rotated", "verb_rotate", "noun", "latest"):
        scores = []
        for j in range(n):
            shift = (j + n // 2) % n
            noun = records[shift if method == "rotated" else j][1]
            verb = records[shift if method in ("rotated", "verb_rotate") else j][2]
            score = 2 * int(bool(q & words(noun))) + int(
                method != "noun" and bool(q & words(verb))
            )
            scores.append((0 if method == "latest" else score, j))
        results[method] = [
            records[j][0] / 30 for _, j in sorted(scores, reverse=True)[:4]
        ]
    return results


def measure(order, bounds):
    lo, hi = bounds
    return {
        f"{m}_{k}_{r}": int(any(lo - r <= t <= hi + r for t in seq[:k]))
        for m, seq in order.items()
        for k in (1, 4)
        for r in (0, 2)
    }


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    path = ROOT / cfg["source"] / "events.json"
    ann = NLQ / "nlq_val.json"
    assert reader.sha(path) == cfg["sha"] and reader.sha(ann) == cfg["nlq"]
    data = read(path)
    pairs = []
    cost = defaultdict(list)
    d = root / "banks"
    d.mkdir(exist_ok=True)
    total = 0
    for v in read(ann)["videos"]:
        vid = v["video_uid"]
        if vid not in data:
            continue
        for clip in v["clips"]:
            k = clip["clip_uid"]
            eligible = [
                (e["time"], e["noun"], e["verb"])
                for e in data[vid]["events"]
                if clip["video_start_frame"] <= e["time"] < clip["video_end_frame"]
            ]
            banks = {}
            for m in MODES:
                buf = bytearray(1024)
                start = 0
                for j, e in enumerate(eligible, 1):
                    append(buf, m, e)
                    got = decode(buf, m)
                    assert (
                        len(buf) == 1024
                        and j - len(got) >= start
                        and got == eligible[j - len(got) : j]
                    )
                    start = j - len(got)
                dst = d / (k + "." + m)
                dst.write_bytes(buf)
                banks[m] = decode(dst.read_bytes(), m)
                cost[m].append([len(eligible), len(banks[m])])
            for i, a in enumerate(clip["annotations"]):
                for j, q in enumerate(a["language_queries"]):
                    total += 1
                    text = (q.get("query") or "").strip()
                    if not text or not q.get("video_end_sec", 0) > q.get(
                        "video_start_sec", 0
                    ):
                        continue
                    orders = {m: retrieve(events, text) for m, events in banks.items()}
                    lo, hi = q["video_start_sec"], q["video_end_sec"]
                    r = {
                        "uid": [k, i, j],
                        "video": vid,
                        "width": hi - lo,
                        "source_count": len(eligible),
                    }
                    for m, order in orders.items():
                        r[m] = measure(order, (lo, hi))
                        r[m]["support"] = int(
                            any(lo - 2 <= t / 30 <= hi + 2 for t, _, _ in banks[m])
                        )
                    pairs.append(r)
    keys = [r["video"] for r in pairs]
    assert total == 1253
    stats = {}
    for m in MODES:
        total, kept = np.sum(cost[m], axis=0).tolist()
        counts = {a: sum(r[m][a] for r in pairs) for a in pairs[0][m]}
        tests = {
            a: inference(
                keys, np.array([r[m]["own_1_2"] - r[m][a + "_1_2"] for r in pairs])
            )
            for a in ("rotated", "noun", "verb_rotate", "latest")
        }
        stats[m] = {
            "total": total,
            "kept": kept,
            "counts": counts,
            "tests": tests,
            "clips": len(cost[m]),
            "empty": sum(not y for x, y in cost[m]),
        }
        print(
            m,
            total,
            kept,
            counts["support"],
            counts["own_1_2"],
            counts["rotated_1_2"],
            counts["latest_1_2"],
            flush=True,
        )
    test = stats["table"]["tests"]["rotated"]
    result = {
        "at": reader.now(),
        "design": DESIGN,
        "complete": True,
        "passed": test["p"] < 0.05 and test["ci"][0] > 0,
        "n": len(keys),
        "videos": len(set(keys)),
        "no_source": sum(not r["source_count"] for r in pairs),
        "stats": stats,
        "rows": pairs,
    }
    write(root / "report.json", result)
    print(len(keys), len(set(keys)), test)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
