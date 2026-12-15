"""Evaluate one-second evidence brackets and distinguish temporal from semantic claims."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_joint_readers import scale
from script.prepare_state_pair import DESIGN, events, inputs, read, reader, write
from script.replay_state_pair import model
from script_core.state_pair import BLOCK, GAP, PHASES, overlaps
from script_core.state_pair_bank import SIZE, PairBank, validate


def attributes(root):
    data = read(root / "input.json")
    master = {(z["video"], z["pnr"]): z["actions"] for z in read(root / "master.json")}
    output = {}
    for z in data["rows"]:
        if data["splits"][z["video"]] != "val":
            continue
        x = z["matches"][0]
        start = x["start"] * 30
        key = x["clip"], z["pnr"] - start
        options = master.get((z["video"], z["pnr"]), [])
        if len(options) != 1:
            continue
        a = options[0]
        f = a["frames"]
        if (
            not a["valid"]
            or a["clip_pnr"] != x["clip_pnr"]
            or f.get("pre_frame") is None
            or f.get("post_frame") is None
        ):
            continue
        assert f["pre_frame"] < z["pnr"] < f["post_frame"]
        noun = a["nouns"][0] if len(a["nouns"]) == 1 else None
        output[key] = {
            "pre": f["pre_frame"] - start,
            "post": f["post_frame"] - start,
            "uid_match": x["uid"] == a["uid"],
            "noun": noun,
            "category": a["category"],
        }
    return output


def rotate(clips, records):
    order = sorted(clips, key=lambda k: (records[k]["video"], k))
    width = max(Counter(records[k]["video"] for k in clips).values())
    other = order[width:] + order[:width]
    if any(
        records[k]["video"] == records[t]["video"]
        for k, t in zip(order, other, strict=True)
    ):
        raise ValueError("impossible distinct sources")
    return dict(zip(order, other, strict=True))


def candidates(root, keys, records):
    meta = read(root / "features.json")
    runs = read(root / "replay.json")
    assert set(runs) == set(keys)
    classifier = model(root)
    out = {}
    max_error = 0
    for k in keys:
        path = root / "features" / (k + ".npz")
        assert reader.sha(path) == meta[k]["sha"]
        with np.load(path) as f:
            x = f["x"]
            mag = f["motion"]
        score = classifier.decision_function(x.reshape(-1, x.shape[2])).reshape(
            30, PHASES
        )
        r = runs[k]
        dest = root / "replay" / (k + ".bank")
        logs = dest.with_suffix(".npy")
        assert (
            reader.sha(dest) == r["sha"]
            and reader.sha(logs) == r["score_sha"]
            and r["tape"] == meta[k]["tape"]
            and r["bytes"] == SIZE
        )
        online = np.load(logs)
        err = float(np.max(np.abs(online - np.stack([score, mag], axis=-1))))
        max_error = max(err, max_error)
        assert err < 1e-9
        selected = score.argmax(axis=1)
        starts = [validate(a) for a, b in PairBank.restore(dest.read_bytes()).read()]
        assert starts == (selected + BLOCK * np.arange(30)).tolist()
        out[k] = {
            "learned": selected,
            "motion": mag.argmax(1),
            "quiet": mag.argmin(1),
            "first": np.zeros(30, int),
            "center": np.full(30, 7),
        }
    donors = rotate(keys, records)
    for k in keys:
        out[k]["donor"] = out[donors[k]]["learned"]
    return out, max_error


def hits(mask, policies):
    # A target belongs to at most one block, including boundary PNRs.
    assert mask.shape == (30, PHASES) and mask.any(axis=1).sum() <= 1
    z = {k: int(mask[np.arange(30), v].any()) * PHASES for k, v in policies.items()}
    z["phase"] = int(mask.sum())
    return z


def summarize(rows):
    keys = np.array([r["video"] for r in rows])
    y = {name: np.array([r["hits"][name] for r in rows]) for name in rows[0]["hits"]}
    return {
        "n": len(rows),
        "videos": len(set(keys)),
        "counts": {name: float(v.sum() / PHASES) for name, v in y.items()},
        "comparisons": {
            name: scale(keys, y["learned"] - v, PHASES)
            for name, v in y.items()
            if name != "learned"
        },
    }


def evaluate(root):
    groups = inputs(root)
    records = events(root)
    keys = groups["val"]
    preds, err = candidates(root, keys, records)
    attrs = attributes(root)
    nouns = Counter((k, z["noun"]) for (k, p), z in attrs.items() if z["noun"])
    kinds = Counter(
        (k, z["noun"], z["category"])
        for (k, p), z in attrs.items()
        if z["noun"] and z["category"]
    )
    starts = np.arange(30)[:, None] * BLOCK + np.arange(PHASES)
    rows = []
    occ = []
    total_oracle = 0
    for k in keys:
        frames = records[k]["frames"]
        targets = overlaps(frames, starts)
        assert len(frames) == len(set(frames))
        counts = targets.sum(-1)
        total_oracle += int(counts.max(axis=1).sum())
        for block in range(30):
            z = {
                m: int(counts[block, v[block]] > 0) * PHASES
                for m, v in preds[k].items()
            }
            z["phase"] = int((counts[block] > 0).sum())
            occ.append({"video": records[k]["video"], "hits": z})
        for i, p in enumerate(frames):
            mask = targets[:, :, i]
            r = {
                "clip": k,
                "video": records[k]["video"],
                "pnr": p,
                "hits": hits(mask, preds[k]),
                "reachable": bool(mask.any()),
            }
            for delta in (-1, 1):
                r[str(delta)] = hits(overlaps([p + delta], starts)[:, :, 0], preds[k])
            if (k, p) in attrs:
                a = attrs[k, p]
                r["uid_match"] = a["uid_match"]
                r["aligned"] = hits(
                    mask
                    & (abs(10 * starts - a["pre"]) <= 15)
                    & (abs(10 * (starts + GAP) - a["post"]) <= 15),
                    preds[k],
                )
                r["enclose"] = hits(
                    mask
                    & (10 * starts <= a["pre"])
                    & (10 * (starts + GAP) >= a["post"]),
                    preds[k],
                )
                if a["noun"]:
                    r["noun_count"] = nouns[k, a["noun"]]
                    if a["category"]:
                        r["kind_count"] = kinds[k, a["noun"], a["category"]]
            rows.append(r)
    assert len(rows) == 4413 and len(occ) == 4170
    stats = {"all": summarize(rows), "occupied": summarize(occ)}
    for m in ("-1", "1", "aligned", "enclose"):
        stats[m] = summarize(
            [{"video": r["video"], "hits": r[m]} for r in rows if m in r]
        )
    for m, subset in {
        "joined": [r for r in rows if "aligned" in r],
        "same_uid": [r for r in rows if r.get("uid_match")],
        "unique_noun": [r for r in rows if r.get("noun_count") == 1],
        "repeated_noun": [r for r in rows if r.get("noun_count", 0) > 1],
        "rare_change": [
            r for r in rows if r.get("noun_count", 0) > 1 and r.get("kind_count") == 1
        ],
        "repeated_change": [r for r in rows if r.get("kind_count", 0) > 1],
    }.items():
        if len({r["video"] for r in subset}) > 1:
            stats[m] = summarize(subset)
    tests = stats["all"]["comparisons"]
    passed = all(
        tests[m]["ci"][0] > 0 and tests[m]["p"] < 0.05 for m in ("motion", "phase")
    )
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "design": DESIGN,
            "complete": True,
            "passed": passed,
            "bytes": SIZE,
            "checks": 139 * 11,
            "max_error": err,
            "oracle": total_oracle,
            "structural": sum(not r["reachable"] for r in rows),
            "stats": stats,
            "rows": rows,
        },
    )
    print("passed", passed, "oracle", total_oracle, stats["all"]["counts"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    evaluate(p.parse_args().out.resolve())
