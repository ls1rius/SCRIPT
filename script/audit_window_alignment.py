"""Offline sensitivity to annotated window placement, no prediction or label access."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from script.audit_long_memory import bank
from script.run_online_pilot import read, reader, write
from script_core.long_memory import interval
from script_core.nested_memory import load_nested


def union_count(ranges):
    count = 0
    last = -1
    for a, b in ranges:
        if b > last:
            count += max(0, b - max(last, a - 1))
            last = b
    return count


def expected(times, seconds, width):
    """Exact chance an integer start hits a slot, no wrap, inclusive final second."""
    if not 1 <= width <= seconds or times != sorted(times):
        raise ValueError("window or times")
    latest = seconds - width
    slots = [int(t) for t in times]
    return union_count((max(0, t - width + 1), min(t, latest)) for t in slots) / (
        latest + 1
    )


def diagnose(series):
    rows = []
    groups = {}
    for data in map(json.loads, (series / "lv.jsonl").read_text().splitlines()):
        key = data["key"]
        folder = series / "states" / key
        if not (folder / "metadata.json").exists():
            continue
        meta = read(folder / "metadata.json")
        if "nested" not in meta:
            continue
        banks = {
            name: bank(folder / f"{name}.bin")
            for name in ("compressed", "time", "novel")
        }
        banks["nested"] = load_nested(folder / "nested.mem", decode=False)[1]
        assert set(banks["compressed"]) <= set(banks["nested"])
        # Timestamp rounding to 1 ms must not drop the final stored observation.
        seconds = int(max(meta["seconds"], max(t[-1] for t in banks.values()))) + 1
        groups[key] = {"seconds": seconds, "n": 0}
        for q in data["qa"]:
            span = interval(q["time_reference"])
            if span is None:
                continue
            start, end = span
            width = end - start
            if width > 60 or end > seconds:
                continue
            groups[key]["n"] += 1
            item = {
                "uid": str(q["uid"]),
                "key": key,
                "start": start,
                "width": width,
                "hits": {},
                "expected": {},
            }
            for k, t in banks.items():
                item["hits"][k] = int(any(start <= x < end for x in t))
                item["expected"][k] = expected(t, seconds, width)
            rows.append(item)
    keys = list(groups)
    summary = {}
    if rows:
        for name in rows[0]["hits"]:
            actual = sum(r["hits"][name] for r in rows)
            baseline = sum(r["expected"][name] for r in rows)
            summary[name] = {
                "observed": actual,
                "expected": baseline,
                "difference": actual - baseline,
            }
    effects = {}
    if rows:
        for name in ["nested", "novel", "time"]:
            per_video = []
            for key in keys:
                group = [r for r in rows if r["key"] == key]
                if not group:
                    continue
                observed = sum(r["hits"][name] - r["hits"]["compressed"] for r in group)
                chance = sum(
                    r["expected"][name] - r["expected"]["compressed"] for r in group
                )
                per_video.append([observed, chance, observed - chance, len(group)])
            d = np.array(per_video)
            ci = None
            if len(d) >= 10:
                rng = np.random.default_rng(1213)
                sums = d[rng.integers(len(d), size=(10000, len(d)))].sum(axis=1)
                ci = np.quantile(
                    100 * sums[:, :3] / sums[:, 3, None], [0.025, 0.975], axis=0
                ).T.tolist()
            effects[name] = {
                "vs_fixed_pp": (100 * d.sum(axis=0)[:3] / len(rows)).tolist(),
                "ci_95pp": ci,
            }
    return {
        "at": reader.now(),
        "videos": len(keys),
        "n": len(rows),
        "metrics": summary,
        "contrasts": effects,
        "columns": ["observed", "uniform_start", "difference"],
        "groups": groups,
        "records": rows,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", type=Path, required=True)
    series = ap.parse_args().series.resolve()
    result = diagnose(series)
    write(series / "window_alignment.json", result)
    print({k: v for k, v in result.items() if k not in ("groups", "records")})
