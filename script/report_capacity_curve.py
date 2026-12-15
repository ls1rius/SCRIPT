"""Video-clustered paired accuracy and retrieval measurements for the capacity study."""

from collections import Counter, defaultdict

import numpy as np

from script.report_long_memory import compare, read
from script_core.capacity_curve import rotate


def verify_rotation(cases, source, key):
    expected = rotate(key, list(cases))
    if source["rotation"] != expected:
        raise ValueError("rotation changed")
    own = {uid: tuple(q["selections"]["k192"]) for uid, q in cases.items()}
    wrong = {uid: tuple(q["selections"]["rotated"]) for uid, q in cases.items()}
    if Counter(own.values()) != Counter(wrong.values()) or any(
        uid == other or wrong[uid] != own[other] for uid, other in expected.items()
    ):
        raise ValueError("invalid assignment")


def collect(roots):
    from script.run_capacity_curve import DESIGN_SHA, reader

    rows = []
    keys = set()
    ids = set()
    for root in roots:
        if reader.sha(root / "design.json") != DESIGN_SHA:
            raise ValueError("different plan")
        spec = read(root / "protocol.json")
        gold = read(root / "evaluation.json")
        sources = read(root / "sources.json")
        cases = read(root / "cases.json")
        if (
            set(cases) != set(spec["videos"])
            or sum(map(len, cases.values())) != spec["questions"]
            or len(gold) != spec["questions"]
        ):
            raise ValueError("missing input")
        if keys.intersection(cases):
            raise ValueError("duplicate video")
        keys.update(cases)
        for key, qs in cases.items():
            verify_rotation(qs, sources[key], key)
            grids = sources[key]["grids"]
            assert set(grids["k16"]) <= set(grids["k64"]) <= set(grids["k192"])
            for uid, q in qs.items():
                if uid in ids or gold[uid]["video"] != key:
                    raise ValueError(uid)
                ids.add(uid)
                res = read(root / "shards/s0" / f"{uid}.json")
                if set(res) != set(q["selections"]) or set(res) != set(grids) | {
                    "text",
                    "rotated",
                }:
                    raise ValueError("arms changed")
                bounds = gold[uid]["bounds"]
                ok, stored, shown = {}, {}, {}
                for arm, v in res.items():
                    t = v["times"]
                    assert (
                        t == q["selections"][arm]
                        and sorted(set(t)) == t
                        and len(t) == (0 if arm == "text" else 16)
                    )
                    assert (
                        len(v["raw"]) == 4
                        and np.isfinite(v["raw"]).all()
                        and v["image_tokens"] == len(t) * 84
                    )
                    ok[arm] = "ABCD"[np.argmax(v["raw"])] == gold[uid]["answer"]
                    if arm == "text":
                        continue
                    grid = grids["k192" if arm == "rotated" else arm]
                    if not set(t) <= set(grid):
                        raise ValueError("read outside cache")
                    if bounds:
                        stored[arm] = any(bounds[0] <= x < bounds[1] for x in grid)
                        shown[arm] = any(bounds[0] <= x < bounds[1] for x in t)
                rows.append(
                    {
                        "uid": uid,
                        "key": key,
                        "ok": ok,
                        "stored": stored,
                        "shown": shown,
                        "bounds": bounds,
                        "identical": res["k192"]["times"] == res["rotated"]["times"],
                    }
                )
    return rows


def summarize(rows, design):
    metrics = {}
    for arm in ["k16", "k64", "k192", "rotated", "text", "nested_top"]:
        group = [r for r in rows if arm in r["ok"]]
        if not group:
            continue
        videos = defaultdict(list)
        for r in group:
            videos[r["key"]].append(r["ok"][arm])
        metrics[arm] = {
            "questions": len(group),
            "correct": sum(r["ok"][arm] for r in group),
            "video_mean": float(np.mean([np.mean(x) for x in videos.values()])),
            "localized": sum(arm in r["stored"] for r in group),
            "stored": sum(r["stored"].get(arm, False) for r in group),
            "shown": sum(r["shown"].get(arm, False) for r in group),
        }
    comparisons = [
        compare(a, b, rows)
        for a, b in design["primary"] + design["secondary"]
        if a in metrics and b in metrics
    ]
    return {
        "questions": len(rows),
        "videos": len({r["key"] for r in rows}),
        "same_control": sum(r["identical"] for r in rows),
        "metrics": metrics,
        "comparisons": comparisons,
    }


def report(roots):
    design = read(roots[0] / "design.json")
    rows = collect(roots)
    short = [r for r in rows if r["bounds"] and r["bounds"][1] - r["bounds"][0] <= 60]
    return {
        "complete": True,
        "all": summarize(rows, design),
        "short_60s": summarize(short, design),
    }
