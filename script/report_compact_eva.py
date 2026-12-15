"""Compact retrieval/QA factorial replay with paired, video-clustered estimates."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_compact_eva import (
    ARMS,
    DESIGN,
    EFFECTS,
    build,
    load_small,
    read,
    reader,
    write,
)
from script.report_reference_mask import contrast
from script.report_suffix_qa import compare_arms, outcomes


def localization(bounds, ts, views):
    if not bounds:
        return {}
    lo, hi = bounds
    if not lo < hi:
        raise ValueError("empty interval")
    result = {"length": hi - lo, "retained": any(lo <= t < hi for t in ts)}
    for margin in (0, 90):
        result[str(margin)] = {
            a: any(lo - margin <= t < hi + margin for t in views[a]) for a in ARMS
        }
    return result


def summarize_hits(rows):
    labeled = [r for r in rows if r["location"]]
    short = [r for r in labeled if 1 <= r["location"]["length"] <= 60]
    groups = {
        "all_labeled": labeled,
        "short": short,
        "stored_short": [r for r in short if r["location"]["retained"]],
    }
    stats = {}
    for label, subset in groups.items():
        stats[label] = {}
        for margin in ("0", "90"):
            h = [{"key": r["key"], "ok": r["location"][margin]} for r in subset]
            stats[label][margin] = {
                "n": len(h),
                "totals": {m: sum(r["ok"][m] for r in h) for m in ARMS},
                "tests": {tag: contrast(h, t) for tag, t in EFFECTS.items()},
            }
    return stats


def hit_breakdown(rows):
    groups = {}
    for row in rows:
        x = row["location"]
        if not x or not 1 <= x["length"] <= 60:
            continue
        name = "".join(str(int(x["0"][m])) for m in ("clip", "eva"))
        g = groups.setdefault(name, {"n": 0, "gained": 0, "lost": 0})
        g["n"] += 1
        delta = row["ok"]["eva"] - row["ok"]["clip"]
        g["gained"] += int(delta == 1)
        g["lost"] += int(delta == -1)
    return groups


def report(root, qa):
    parts, ledger = build(root)
    assert read(root / "ledger.json") == ledger
    enc = root / "encoder/shards/s0"
    resources = {}
    for tag in ("clip", "eva"):
        stats = [read(enc / (k + "." + tag + ".json")) for k in ledger]
        elapsed = [r["seconds"] for r in stats]
        resources[tag] = {
            "seconds": sum(elapsed),
            "median": float(np.median(elapsed)),
            "peak_mib": max(r["peak_mib"] for r in stats),
            "repeat": read(enc / (tag + ".gate.json")),
        }
    rows = []
    gates = []
    for i, (tasks, p) in enumerate(parts):
        labels = read(p / "evaluation.json")
        d = root / f"qa-{i}"
        reader.clean.verify(d)
        assert (
            read(d / "queries.json") == tasks
            and reader.sha(d / "design.json") == DESIGN
        )
        assert read(d / "protocol.json")["model"] == str(reader.MODEL_7B)
        if qa:
            assert read(d / "control/queue_status.json")["state"] == "complete"
            folder = d / "shards/s0"
            assert read(folder / "progress.json")["completed"] == len(labels)
            g = read(folder / "gate.json")
            assert g["delta"] <= 0.05
            gates.append(g)
        for key, group in tasks.items():
            assert (d / "banks" / key).resolve() == (
                p / "data" / (key + ".small")
            ).resolve()
            _, ts, _ = load_small(d / "banks" / key)
            for u, case in group.items():
                assert labels[u]["video"] == key
                views = case["views"]
                row = {
                    "key": key,
                    "uid": u,
                    "location": localization(labels[u]["bounds"], ts, views),
                    "shared": len(set(views["clip"]) & set(views["eva"])),
                }
                if qa:
                    name = u + ".json"
                    scores = read(folder / name)
                    old = read(p / "shards/s0" / name)["compact"]
                    if u == g["uid"]:
                        assert (
                            abs(
                                np.max(
                                    abs(np.subtract(scores["clip"]["raw"], old["raw"]))
                                )
                                - g["delta"]
                            )
                            < 1e-9
                        )
                    else:
                        assert "clip" not in scores
                    scores["clip"] = old
                    for tag, value in scores.items():
                        assert (
                            value["times"] == views[tag]
                            and value["image_tokens"] == 1344
                            and len(value["raw"]) == 4
                            and np.isfinite(value["raw"]).all()
                        )
                    row.update(
                        outcomes(
                            {m: v["raw"] for m, v in scores.items()},
                            "ABCD".index(labels[u]["answer"]),
                            ARMS,
                        )
                    )
                    row["seconds"] = {m: v["seconds"] for m, v in scores.items()}
                rows.append(row)
    assert len(rows) == len({r["uid"] for r in rows}) == 1274
    loc = summarize_hits(rows)
    assert loc["short"]["0"]["n"] == 900 and loc["short"]["0"]["totals"]["clip"] == 178
    result = {
        "at": reader.now(),
        "encoder": resources,
        "max_clip_delta": max(r["delta"] for r in ledger.values()),
        "shared": float(np.mean([r["shared"] for r in rows])),
        "hits": loc,
        "rows": rows,
    }
    if qa:
        assert loc == read(root / "retrieval.json")["hits"]
        main = compare_arms(rows, True, ARMS, EFFECTS, "direct")
        assert main["totals"]["clip"] == 515
        t = main["tests"]["interaction"]
        main["matching_supported"] = (
            main["passed"] and t["ci_pp"][0] > 0 and t["video_sign_flip_p"] < 0.05
        )
        result.update(
            gates=gates,
            qa=main,
            short_breakdown=hit_breakdown(rows),
            reader_seconds={m: sum(r["seconds"][m] for r in rows) for m in ARMS},
        )
        print(main, flush=True)
    print(loc["short"]["0"]["totals"], flush=True)
    write(root / ("report.json" if qa else "retrieval.json"), result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--qa", action="store_true")
    a = p.parse_args()
    report(a.out.resolve(), a.qa)
