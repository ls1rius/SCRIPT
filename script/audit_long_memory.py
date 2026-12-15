"""Summarize storage costs, temporal gaps and coverage before query selection."""

import argparse
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from script.run_online_pilot import read, reader, write
from script_core.long_memory import CAPACITY, PIXELS, SLOT, interval
from script_core.nested_memory import load_nested
from script_core.variable_memory import THUMB


def bank(path):
    step = {"raw": PIXELS + 4, "compressed": SLOT}.get(path.stem)
    times = []
    with path.open("rb") as f:
        n = struct.unpack("<I", f.read(4))[0]
        while h := f.read(8):
            t, length = struct.unpack("<II", h)
            times.append(t / 1000)
            f.seek(step - 8 if step else length + THUMB, 1)
        assert f.tell() == path.stat().st_size <= CAPACITY
    assert len(times) <= n and times == sorted(set(times))
    return times


def audit(series):
    rows = {
        r["key"]: r["qa"]
        for r in map(json.loads, (series / "lv.jsonl").read_text().splitlines())
    }
    values = {}
    for key, qa in rows.items():
        folder = series / "states" / key
        if not (folder / "metadata.json").exists():
            continue
        meta = read(folder / "metadata.json")
        stats = {}
        files = meta["hashes"].copy()
        if "nested" in meta:
            files["nested.mem"] = meta["nested"]["sha256"]
        for filename, digest in files.items():
            p = folder / filename
            if reader.sha(p) != digest:
                raise ValueError(p)
            if p.suffix == ".mem":
                n, times, _ = load_nested(p, decode=False)
                if n != meta["samples"] or not set(
                    bank(folder / "compressed.bin")
                ) <= set(times):
                    raise ValueError("missing baseline sites")
            else:
                times = bank(p)
            gaps = np.diff([0, *times, meta["seconds"]])
            hits = {}
            for q in qa:
                bounds = interval(q["time_reference"])
                if (
                    bounds
                    and bounds[0] <= meta["seconds"]
                    and bounds[1] - bounds[0] <= 60
                ):
                    hits[str(q["uid"])] = any(bounds[0] <= s < bounds[1] for s in times)
            stats[p.stem] = {
                "count": len(times),
                "bytes": p.stat().st_size,
                "max_gap": float(gaps.max()),
                "mean_wait": float((gaps**2).sum() / (2 * meta["seconds"])),
                "short": hits,
            }
        values[key] = stats
    shared = [k for k in values if "novel" in values[k]]
    metrics = {}
    if shared:
        for name in ("raw", "compressed", "time", "novel"):
            entries = [values[k][name] for k in shared]
            metrics[name] = {
                a: float(np.mean([r[a] for r in entries]))
                for a in ("count", "bytes", "max_gap", "mean_wait")
            }
            metrics[name]["short_total"] = sum(len(r["short"]) for r in entries)
            metrics[name]["short_hit"] = sum(sum(r["short"].values()) for r in entries)
    nested = [k for k in values if "nested" in values[k]]
    comparison = {}
    if nested:
        for name in ("compressed", "time", "novel", "nested"):
            entries = [values[k][name] for k in nested]
            comparison[name] = {
                "count": float(np.mean([r["count"] for r in entries])),
                "max_gap": float(np.mean([r["max_gap"] for r in entries])),
                "short_total": sum(len(r["short"]) for r in entries),
                "short_hit": sum(sum(r["short"].values()) for r in entries),
            }
        changes = []
        for key in nested:
            old = values[key]["compressed"]["short"]
            new = values[key]["nested"]["short"]
            assert old.keys() == new.keys() and all(
                not hit or new[i] for i, hit in old.items()
            )
            if old:
                changes.append((sum(new.values()) - sum(old.values()), len(old)))
        if len(changes) >= 10:
            rng = np.random.default_rng(1213)
            sample = np.array(changes)[
                rng.integers(len(changes), size=(10000, len(changes)))
            ].sum(axis=1)
            comparison["gain_95pp"] = np.quantile(
                sample[:, 0] * 100 / sample[:, 1], [0.025, 0.975]
            ).tolist()
    return {
        "at": reader.now(),
        "videos_with_all_banks": len(shared),
        "matched_means": metrics,
        "nested_videos": len(nested),
        "nested_matched": comparison,
        "per_video": values,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", type=Path, required=True)
    root = ap.parse_args().series.resolve()
    result = audit(root)
    write(root / "storage.json", result)
    print(result["videos_with_all_banks"], result["matched_means"])
