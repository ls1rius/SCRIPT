"""Matched-delay replay and optional human event-time proxy on EgoProbe.

All metrics concern temporal coverage only. Narration times are privileged
annotations and must not be confused with outputs of a visual detector.
"""

import json
import math
import mmap
import re
import sys
from bisect import bisect_left
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script_core.online_retention import spread


def event_grid(path, sources):
    # Read one video at a time from the large top-level object.
    marker = re.compile(rb'"([a-f0-9-]{36})":\s*\{\s*"narration_pass_')
    result = {}
    with (
        path.open("rb") as f,
        mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):
        matches = list(marker.finditer(data))
        for j, match in enumerate(matches):
            uid = match[1].decode()
            if uid not in sources:
                continue
            pos = data.find(b"{", match.start())
            end = matches[j + 1].start() if j + 1 < len(matches) else len(data)
            record, _ = json.JSONDecoder().raw_decode(data[pos:end].decode())
            times = [
                e["timestamp_sec"]
                for name, v in record.items()
                if name.startswith("narration_pass_")
                for e in v["narrations"]
            ]
            result[uid] = sorted({math.ceil(t * 4) for t in times if t >= 0})
    return result


def interference(records, labels):
    """Score annotated time intervals for distractors, never turn a point into a span."""
    from collections import Counter

    eligible = []
    for r in records:
        if not r["sample_id"].startswith("echo_"):
            continue
        ann = labels[r["sample_id"]]
        ids = {i for o in ann.get("option_annotations", []) for i in o["event_ids"]}
        windows = [
            e["window"]
            for e in ann["context"]["related_events"]
            if e["event_id"] in ids
        ]
        if not windows or any(
            w["type"] != "interval"
            or not r["end_s"] <= w["start_sec"] < w["end_sec"] <= r["query_s"]
            for w in windows
        ):
            continue
        eligible.append((r, windows))
    result = {}
    for k in (16, 32, 128, 512):
        counts = Counter()
        for r, windows in eligible:
            times = [x / 4 for x in spread(math.ceil(r["query_s"] * 4), k)]
            target = r["stats"][f"spread{k}"]
            distractor = any(
                w["start_sec"] <= t < w["end_sec"] for t in times for w in windows
            )
            state = (
                ("both" if target else "distractor_only")
                if distractor
                else ("target_only" if target else "neither")
            )
            counts[state] += 1
        result[k] = dict(counts)
    return {"eligible": len(eligible), "counts": result}


def offset_probe(records, events):
    """Delayed event triggers as a timing control. Score one common subset."""
    from collections import defaultdict

    import numpy as np

    values = defaultdict(list)
    delays = (0, 1, 3, 10, 30)
    for r in records:
        ts = events.get(r["source"], [])
        n = math.ceil(4 * r["query_s"])
        if bisect_left(ts, n - 4 * max(delays)) < 128:
            continue
        result = [r["stats"]["spread128"]]
        for d in delays:
            m = bisect_left(ts, n - 4 * d)
            result.append(
                int(
                    any(
                        r["start_s"] <= ts[i] / 4 + d < r["end_s"]
                        for i in spread(m, 128)
                    )
                )
            )
        values[r["source"]].append(result)
    counts = np.asarray([np.sum(rows, axis=0) for rows in values.values()])
    sizes = np.asarray([len(rows) for rows in values.values()])
    draw = np.random.default_rng(1213).integers(len(values), size=(5000, len(values)))
    delta = counts[:, 1] - counts[:, 0]
    samples = 100 * delta[draw].sum(axis=1) / sizes[draw].sum(axis=1)
    return {
        "n": int(sizes.sum()),
        "sources": len(values),
        "spread128": int(counts[:, 0].sum()),
        "event_hits_by_offset_s": dict(zip(delays, counts[:, 1:].sum(axis=0).tolist())),
        "zero_vs_spread_source_bootstrap_pp": np.percentile(
            samples, [2.5, 97.5]
        ).tolist(),
    }


def probe(root, annotations=None):
    records = [
        json.loads(line)
        for line in (root / "delay_rows.jsonl").read_text().splitlines()
    ]
    streams = json.loads((root / "meta/streams.json").read_text())
    duration = {
        r["source_stream_id"]: r["duration_sec"]
        for r in streams
        if r["source_dataset"] == "qaego4d"
    }
    valid = [r for r in records if r["end_s"] + 1800 <= duration[r["source"]]]
    out = {
        "matched_n": len(valid),
        "matched_videos": len({r["source"] for r in valid}),
        "timeline": {},
    }
    for k in (32, 128, 512):
        steps = {}
        previous = None
        for lag in (0, 30, 60, 300, 600, 1200, 1800):
            retained = set()
            for r in valid:
                end = r["end_s"]
                n = math.ceil(4 * (end + lag))
                if any(r["start_s"] <= i / 4 < end for i in spread(n, k)):
                    retained.add(r["sample_id"])
            if previous is not None:
                assert retained <= previous
            steps[lag] = len(retained)
            previous = retained
        out["timeline"][k] = steps
    labels = {
        a["sample_id"]: a
        for a in json.loads((root / "meta/annotations.json").read_text())
    }
    out["echo_interference"] = interference(records, labels)
    if annotations:
        events = event_grid(annotations, {r["source"] for r in records})
        out["annotated_sources"] = len(events)
        out["offset_check"] = offset_probe(records, events)
        out["event_proxy"] = {}
        for k in (16, 32, 128, 512):
            stats = {}
            for r in records:
                ts = events.get(r["source"], [])
                n = math.ceil(4 * r["query_s"])
                m = bisect_left(ts, n)
                if m < k:
                    continue
                retained = [ts[i] for i in spread(m, k)]
                regular = spread(n, k)
                end = r["end_s"]
                lo, hi = math.ceil(r["start_s"] * 4), math.ceil(end * 4)
                target = any(lo <= t < hi for t in retained)
                control = any(lo <= t < hi for t in regular)
                assert control == r["stats"][f"spread{k}"]
                for name in [
                    "all",
                    r["sample_id"].split("_")[0],
                    "prefix_ge30m" if r["query_s"] >= 1800 else "prefix_lt30m",
                ]:
                    g = stats.setdefault(
                        name,
                        {"n": 0, "spread": 0, "events": 0, "gains": 0, "losses": 0},
                    )
                    g["n"] += 1
                    g["events"] += target
                    g["spread"] += control
                    g["gains"] += target and not control
                    g["losses"] += control and not target
            out["event_proxy"][k] = stats
    print(json.dumps(out, indent=2))
    (root / "events.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    probe(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
