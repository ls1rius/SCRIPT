"""Time-only retention audit on the video-relative part of EgoProbe (no pixels)."""

import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script_core.online_retention import spread


def inclusion(n, m, k):
    """Probability of at least one hit for a uniform reservoir, without replacement."""
    k = min(n, k)
    if m > n - k:
        return 1.0
    return 1 - math.prod(1 - m / (n - j) for j in range(k))


def audit(root):
    meta = root / "meta"
    questions, annotations, streams = [
        json.loads((meta / f"{name}.json").read_text())
        for name in ("questions", "annotations", "streams")
    ]
    context = {a["sample_id"]: a["context"] for a in annotations}
    videos = {s["stream_id"]: s for s in streams}
    groups = {}
    rows = []
    for q in questions:
        if q["source_dataset"] != "qaego4d" or q["qa_format"] != "single_turn":
            continue
        uid = q["sample_id"]
        source = videos[q["stream_id"]]
        assert (
            source["coordinate_system"] == "video_relative"
            and source["time_origin"] == "video_start"
        )
        (target,) = context[uid]["target_evidence"]
        start, end = target["start_sec"], target["end_sec"]
        time = q["query_time_sec"]
        assert 0 <= start < end <= time
        lag = time - end
        # grid times j / 4 in [0,query). All observations are available only once.
        n, lo, hi = [math.ceil(x * 4) for x in (time, start, end)]
        stats = {"all4fps": int(hi > lo)}
        for k in (16, 32, 128, 512):
            stats[f"spread{k}"] = int(any(lo <= i < hi for i in spread(n, k)))
            stats[f"reservoir{k}"] = inclusion(n, hi - lo, k)
            stats[f"recent{k}"] = int(hi > max(lo, n - k))
        row = {
            "sample_id": uid,
            "source": source["source_stream_id"],
            "query_s": time,
            "start_s": start,
            "end_s": end,
            "lag_s": lag,
            "span_s": end - start,
            "stats": stats,
        }
        rows.append(row)
        duration = (
            "prefix_lt10m"
            if time < 600
            else "prefix_10to30m"
            if time < 1800
            else "prefix_30to60m"
            if time < 3600
            else "prefix_ge60m"
        )
        delay = (
            "delay_lt5m"
            if lag < 300
            else "delay_5to20m"
            if lag < 1200
            else "delay_20to60m"
            if lag < 3600
            else "delay_ge60m"
        )
        for group in ["all", q["subset"], duration, delay]:
            groups.setdefault(group, []).append(row)
    assert len({r["sample_id"] for r in rows}) == len(rows)
    report = {}
    for group, records in groups.items():
        counts = {k: sum(r["stats"][k] for r in records) for k in records[0]["stats"]}
        report[group] = {
            "n": len(records),
            "streams": len({r["source"] for r in records}),
            "median_s": {
                k: median(r[k] for r in records) for k in ("query_s", "lag_s", "span_s")
            },
            "hits": counts,
        }
        print(
            group,
            len(records),
            {k: round(v, 1) for k, v in counts.items() if not k.startswith("recent")},
        )
    result = {
        "fps": 4,
        "interval": "[start,end)",
        "inputs": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in meta.glob("*.json")
        },
        "groups": report,
    }
    (root / "delay.json").write_text(json.dumps(result, indent=2))
    (root / "delay_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
