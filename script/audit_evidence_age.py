"""Descriptive evidence survival on verified LVBench streams, no model calls."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_long_memory import bank
from script.run_online_pilot import read, reader, write
from script_core.evidence_age import BINS, CAPS, DELAYS, age_group, sites, trace
from script_core.long_memory import interval

DESIGN = "328d4e15ccae70e77fd5687ceead04f3b13848f0516c87ff0ae422aec1188a46"


def collect(series, curve, part, direct=()):
    manifest = read(curve / "cohort.json")
    if reader.sha(series / "lv.jsonl") != manifest["source_sha"]:
        raise ValueError("source changed")
    records = {
        r["key"]: r["qa"]
        for r in map(json.loads, (series / "lv.jsonl").read_text().splitlines())
    }
    keys = {
        "dev": set(manifest["excluded"]),
        "storage": set(records),
        "test": set(manifest["test"]),
    }[part]
    predictions = {}
    if part == "dev":
        for d in direct:
            assert read(d / "report.json")["complete"]
            for key in read(d / "queries.json"):
                assert key not in predictions
                predictions[key] = (d, "top")
    if part == "test":
        if not read(curve / "test_report.json")["complete"]:
            raise ValueError("test unfinished")
        for file in sorted((curve / "test").glob("batch-*/report.json")):
            d = file.parent
            assert read(file)["complete"]
            for key in read(d / "protocol.json")["videos"]:
                assert key not in predictions
                predictions[key] = (d, "k192")
    if part != "storage":
        assert set(predictions) == keys
    ids = set()
    rows = []
    rejected = []
    for key in sorted(keys):
        state = series / "states" / key
        m = read(state / "metadata.json")
        n = m["samples"]
        if (
            n != int(m["seconds"]) + 1
            or reader.sha(state / "compressed.bin") != m["hashes"]["compressed.bin"]
        ):
            raise ValueError(("1Hz coverage or hash failed", key))
        times = bank(state / "compressed.bin")
        if tuple(map(int, times)) != sites(n, 192):
            raise ValueError(("ordinal mismatch", key))
        for q in records[key]:
            uid = str(q["uid"])
            assert uid not in ids
            ids.add(uid)
            bounds = interval(q["time_reference"])
            if not bounds or not (0 <= bounds[0] < bounds[1] <= n):
                rejected.append(
                    {"uid": uid, "key": key, "bounds": bounds, "seconds": n}
                )
                continue
            lo, hi = bounds
            age = n - hi
            r = {
                "uid": uid,
                "key": key,
                "seconds": n,
                "bounds": bounds,
                "width": hi - lo,
                "age": age,
                "group": age_group(age),
                "trace": {str(k): trace(n, k, lo, hi) for k in CAPS},
            }
            stored = r["trace"]["192"]["at_query"]
            assert stored == any(lo <= t < hi for t in times)
            if predictions:
                path, arm = predictions[key]
                result = read(path / "shards/s0" / f"{uid}.json")[arm]
                selected = result["times"]
                assert (
                    len(selected) == 16
                    and sorted(set(selected)) == selected
                    and set(selected) <= set(times)
                )
                shown = any(lo <= t < hi for t in selected)
                correct = "ABCD"[np.argmax(result["raw"])] == q["answer"]
                if shown and not stored:
                    raise ValueError("read outside memory")
                r.update(shown=shown, correct=correct)
            rows.append(r)
    assert len(ids) == {"dev": 275, "storage": 1549, "test": 1274}[part]
    return rows, rejected


def summarize(rows):
    def group(values):
        base = {
            "n": len(values),
            "videos": len({r["key"] for r in values}),
            "stores": {},
        }
        for k in CAPS:
            z = [r["trace"][str(k)] for r in values]
            a, b = [sum(t[m] for t in z) for m in ("at_end_of_event", "at_query")]
            base["stores"][str(k)] = {
                "event": a,
                "evicted": a - b,
                "query": b,
                "expected": sum(t["expected"] for t in z),
                "age_matched": sum(t["age_matched"] for t in z),
            }
        if values and "shown" in values[0]:
            counts = Counter()
            ok = Counter()
            for r in values:
                z = r["trace"]["192"]
                if not z["at_end_of_event"]:
                    stage = "absent_at_event_end"
                elif not z["at_query"]:
                    stage = "evicted"
                elif not r["shown"]:
                    stage = "not_selected"
                else:
                    stage = "shown_correct" if r["correct"] else "shown_wrong"
                counts[stage] += 1
                ok[stage] += int(r["correct"])
            base.update(
                stages=dict(counts), correct_by_stage=dict(ok), correct=sum(ok.values())
            )
            assert sum(counts.values()) == len(values)
        return base

    joint = [r for r in rows if r["age"] >= max(DELAYS)]
    delayed = {
        "n": len(joint),
        "videos": len({r["key"] for r in joint}),
        "delays_s": list(DELAYS),
    }
    for k in CAPS:
        delayed[str(k)] = [
            sum(r["trace"][str(k)]["delays"][str(d)] for r in joint) for d in DELAYS
        ]
    return {
        "all": group(rows),
        "by_age": {g: group([r for r in rows if r["group"] == g]) for g in BINS},
        "joint": delayed,
    }


def run(series, curve, study, part, direct):
    if reader.sha(study / "design.json") != DESIGN:
        raise ValueError("design")
    rows, rejected = collect(series, curve, part, direct)
    result = {
        "at": reader.now(),
        "part": part,
        "excluded": rejected,
        "all_widths": summarize(rows),
        "short": summarize([r for r in rows if r["width"] <= 60]),
        "rows": rows,
    }
    write(study / (part + ".json"), result)
    print("excluded", len(rejected), "short", result["short"]["joint"])
    for g, v in result["short"]["by_age"].items():
        print(g, v["n"], v["stores"]["192"], v.get("stages", {}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["series", "curve", "study"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--part", choices=["dev", "storage", "test"], required=True)
    p.add_argument("--direct", type=Path, nargs="+", default=[])
    a = p.parse_args()
    run(a.series, a.curve, a.study, a.part, a.direct)
