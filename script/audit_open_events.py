"""Same 1 KiB at every prefix, with raw searchable lines vs stem fingerprints."""

import argparse
import json
import math
import mmap
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_event_nlq import NLQ, inference, read, reader, words, write
from script_core.open_events import fingerprint, push, restore

DESIGN = "8999964d48e443bfb2ee2dbfecf0d8a64e8cc50f9033a8af79d2d844c463a58f"
MODES = ("raw", "full", "change", "stride")


def extract(path, keys):
    # Decode only top-level records that are in this cohort.
    pattern = re.compile(rb'"([0-9a-f-]{36})":\s*\{')
    found = {}
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        for match in pattern.finditer(buf):
            k = match[1].decode()
            if k not in keys:
                continue
            start = match.end() - 1
            window = 2**18
            while True:
                try:
                    rec, _ = json.JSONDecoder().raw_decode(
                        buf[start : start + window].decode("utf8", errors="ignore")
                    )
                    break
                except json.JSONDecodeError:
                    if window >= 2**26:
                        raise
                    window *= 2
            assert k not in found
            found[k] = rec.get("narration_pass_1", {}).get("narrations", [])
    return found


def tokenize(x):
    return words(re.sub(r"(?i)(?:#[co]\b|\b[co]\b)", " ", x))


def bank(lines, mode):
    b = bytearray(1024)
    accepted = []
    start = 0
    for t, line in lines:
        terms = frozenset(fingerprint(w) for w in tokenize(line))
        if push(b, mode, t, line, terms):
            accepted.append((t, line if mode == "raw" else terms))
        rows = restore(b, mode)
        assert (
            len(b) == 1024
            and len(accepted) - len(rows) >= start
            and rows == accepted[len(accepted) - len(rows) :]
        )
        start = len(accepted) - len(rows)
    return b, len(accepted)


def readout(data, mode, text):
    entries = restore(data, mode)
    times = [t for t, x in entries]
    tokens = [tokenize(x) if mode == "raw" else x for t, x in entries]
    q = words(text) if mode == "raw" else frozenset(fingerprint(v) for v in words(text))
    n = len(times)
    scores = [len(t & q) / math.sqrt(max(1, len(t))) for t in tokens]

    def rank(shift):
        return [
            times[i]
            for i in sorted(
                range(n), key=lambda i: (scores[(i + shift) % n], i), reverse=True
            )[:4]
        ]

    return rank(0), rank(n // 2), times


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    old = read(src / "report.json")
    cohort = {tuple(r["uid"]): r for r in old["rows"]}
    path = NLQ / "narration.json"
    assert (
        reader.sha(path) == cfg["narration"]
        and reader.sha(NLQ / "nlq_val.json") == read(src / "design.json")["nlq"]
    )
    ids = {r["video"] for r in old["rows"]}
    data = extract(path, ids)
    print("parents", len(data), len(ids), flush=True)
    d = root / "banks"
    d.mkdir(exist_ok=True)
    rows = []
    vocab = set()
    counts = {m: Counter() for m in MODES}
    for v in read(NLQ / "nlq_val.json")["videos"]:
        vid = v["video_uid"]
        if vid not in ids:
            continue
        for clip in v["clips"]:
            k = clip["clip_uid"]
            start = clip["video_start_frame"]
            lines = sorted(
                [
                    (r["timestamp_frame"] - start, r["narration_text"])
                    for r in data.get(vid, [])
                    if start <= r["timestamp_frame"] < clip["video_end_frame"]
                ],
                key=lambda x: x[0],
            )
            for _, line in lines:
                vocab.update(tokenize(line))
            caches = {}
            for m in MODES:
                b, c = bank(lines, m)
                p = d / (k + "." + m)
                p.write_bytes(b)
                caches[m] = p.read_bytes()
                entries = restore(caches[m], m)
                counts[m].update(
                    clips=1,
                    arrivals=len(lines),
                    writes=c,
                    retained=len(entries),
                    duration=(entries[-1][0] - entries[0][0]) / 30 if entries else 0,
                )
            for j, a in enumerate(clip["annotations"]):
                for i, q in enumerate(a["language_queries"]):
                    key = k, j, i
                    if key not in cohort:
                        continue
                    vocab.update(words(q["query"]))
                    order = {m: readout(b, m, q["query"]) for m, b in caches.items()}
                    lo, hi = q["video_start_sec"], q["video_end_sec"]

                    def hit(times, left=lo, right=hi, offset=start, tol=2):
                        return int(
                            any(
                                left - tol <= (offset + t) / 30 <= right + tol
                                for t in times
                            )
                        )

                    row = {
                        "uid": key,
                        "video": vid,
                        "empty": cohort[key]["source_count"] == 0,
                    }
                    for m, (normal, shuffle, times) in order.items():
                        row[m] = {
                            "top1": hit(normal[:1]),
                            "top4": hit(normal),
                            "shift": hit(shuffle[:1]),
                            "exact": hit(normal[:1], tol=0),
                            "support": hit(times),
                        }
                    rows.append(row)
    keys = [r["video"] for r in rows]
    assert len(rows) == len({r["uid"] for r in rows}) == 1253
    stats = {}
    for m in MODES:
        c = dict(counts[m])
        c.update({f: sum(r[m][f] for r in rows) for f in rows[0][m]})
        c["empty_hits"] = sum(r[m]["top1"] for r in rows if r["empty"])
        stats[m] = c
    tests = {}
    for a, b in [("full", "raw"), ("change", "full"), ("stride", "full")]:
        tests[a + "_" + b] = inference(
            keys, np.array([r[a]["top1"] - r[b]["top1"] for r in rows])
        )
    test = tests["full_raw"]
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "stats": stats,
            "design": DESIGN,
            "parents_found": len(data),
            "words": len(vocab),
            "collisions": len(vocab) - len(set(map(fingerprint, vocab))),
            "tests": tests,
            "passed": test["ci"][0] > 0 and test["p"] < 0.05,
            "rows": rows,
        },
    )
    print(stats, test, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
