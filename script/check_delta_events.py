"""Independent encoding ablations and exact rational comparison of lexical scores."""

import argparse
import math
import struct
import sys
import zlib
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_open_events import NLQ, extract, read, reader, tokenize, words, write
from script.check_missed_evidence import exact
from script.report_mid_ties import inference
from script_core.delta_events import unpack

DESIGN = "c0bb904931a1031201442c1f35bcf9de710a846042a9a51677c2f94657105ce0"
NAMES = ["raw", "literal", "literal_delta", "table", "table_delta"]


def varint(v):
    return bytes([v]) if v < 128 else bytes([(v % 128) | 128]) + varint(v // 128)


def encode(rows, key):
    table = {}
    parts = []
    prev = 0
    for t, line, stems in rows:
        parts.append(
            varint(t - prev) if key.endswith("_delta") else struct.pack("<H", t)
        )
        prev = t
        if key.startswith("table"):
            ids = [table.setdefault(s, len(table)) for s in sorted(stems)]
            if len(table) > 255:
                return b"x" * 1025
            parts.append(bytes([len(ids), *ids]))
        else:
            buf = (line if key == "raw" else " ".join(sorted(stems))).encode("utf8")
            parts.append(struct.pack("<H", len(buf)) + buf)
    if table:
        parts.insert(
            0, bytes([len(table)]) + b"".join(w.encode() + bytes(1) for w in table)
        )
    return zlib.compress(b"".join(parts), 1)


def replay(seq, key):
    start = 0
    b = bytes(1024)
    for i in range(1, len(seq) + 1):
        if key != "raw" and not seq[i - 1][2]:
            raise ValueError("empty tokens")
        while start < i:
            x = encode(seq[start:i], key)
            if len(x) <= 1022:
                break
            start += 1
        assert start < i
        b = (struct.pack("<H", len(x)) + x).ljust(1024, b"\0")
    return start, b


def run(root):
    assert reader.sha(root / "ablation_design.json") == DESIGN
    src = ROOT / read(root / "design.json")["source"]
    base = {tuple(v["uid"]): v for v in read(root / "report.json")["rows"]}
    ids = {r["video"] for r in base.values()}
    data = extract(NLQ / "narration.json", ids)
    counts = Counter()
    rows = []
    gains = Counter()
    for v in read(NLQ / "nlq_val.json")["videos"]:
        vid = v["video_uid"]
        if vid not in ids:
            continue
        for c in v["clips"]:
            k = c["clip_uid"]
            start = c["video_start_frame"]
            seq = sorted(
                [
                    (
                        r["timestamp_frame"] - start,
                        r["narration_text"],
                        tokenize(r["narration_text"]),
                    )
                    for r in data[vid]
                    if start <= r["timestamp_frame"] < c["video_end_frame"]
                ],
                key=lambda z: z[0],
            )
            first = {"all": 0}
            for key in NAMES:
                first[key], buf = replay(seq, key)
                if key == "raw":
                    assert buf == (src / "banks" / (k + ".raw")).read_bytes()
                if key == "table_delta":
                    assert buf == (root / "banks" / (k + ".full")).read_bytes()
                    assert unpack(buf) == [(t, x) for t, _, x in seq[first[key] :]]
            first["common"] = max(first["raw"], first["table_delta"])
            for key, index in first.items():
                counts[key] += len(seq) - index
            for j, a in enumerate(c["annotations"]):
                for i, q in enumerate(a["language_queries"]):
                    u = k, j, i
                    if u not in base:
                        continue
                    target = words(q["query"])
                    ranked = sorted(
                        range(len(seq)),
                        key=lambda n: (
                            Fraction(len(target & seq[n][2]) ** 2, len(seq[n][2])),
                            n,
                        ),
                        reverse=True,
                    )
                    r = {"uid": u, "video": vid}
                    for key, begin in first.items():
                        ts = [(seq[n][0] + start) / 30 for n in ranked if n >= begin]
                        hits = [
                            q["video_start_sec"] - 2 <= t <= q["video_end_sec"] + 2
                            for t in ts
                        ]
                        r[key] = int(any(hits[:1]))
                        r[key + "_4"] = int(any(hits[:4]))
                        r[key + "_support"] = int(any(hits))
                    assert (
                        base[u]["raw"] == r["raw"]
                        and base[u]["full"] == r["table_delta"]
                        and base[u]["full_4"] == r["table_delta_4"]
                    )
                    gains["gain"] += int(r["table_delta"] > r["raw"])
                    gains["loss"] += int(r["table_delta"] < r["raw"])
                    gains["new_support"] += int(
                        r["table_delta"] > r["raw"] and not r["raw_support"]
                    )
                    rows.append(r)
    assert len(rows) == len(base) == 1253
    totals = {k: sum(r[k] for r in rows) for k in rows[0] if k not in ("uid", "video")}
    tests = {}
    for a, b in [
        ("literal", "raw"),
        ("literal_delta", "literal"),
        ("table", "literal"),
        ("table_delta", "table"),
        ("table_delta", "literal_delta"),
        ("table_delta", "raw"),
    ]:
        delta = Counter()
        for r in rows:
            delta[r["video"]] += r[a] - r[b]
        result = inference(
            [r["video"] for r in rows], np.array([r[a] - r[b] for r in rows])
        )
        assert math.isclose(result["p"], exact(list(delta.values())))
        tests[a + "_vs_" + b] = result
    write(
        root / "ablation.json",
        {
            "design": DESIGN,
            "counts": counts,
            "totals": totals,
            "gains": gains,
            "tests": tests,
            "rows": rows,
        },
    )
    print(counts, totals, gains, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
