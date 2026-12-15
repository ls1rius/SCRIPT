"""Offline, label-only audit of retrieval on stored LVBench frames.

All alternative-question selections are used for measurement only. They do not
feed a reader or affect the stored state for any question.
"""

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from script.audit_long_memory import bank
from script.run_online_pilot import read, reader, write
from script_core.long_memory import choose
from script_core.nested_memory import load_nested


def hits(bounds, times):
    return any(bounds[0] <= t < bounds[1] for t in times)


def random_hit(n, m, k=16):
    if not 0 <= m <= n or not 0 <= k <= n:
        raise ValueError("sample shape")
    return 1 - math.comb(n - m, k) / math.comb(n, k)


def retrieval_stats(available, chosen, bounds, others):
    if (
        len(chosen) != 16
        or chosen != sorted(set(chosen))
        or not set(chosen) <= set(available)
    ):
        raise ValueError("selection outside cache or invalid order/count")
    m = sum(bounds[0] <= t < bounds[1] for t in available)
    actual = hits(bounds, chosen)
    placebo = (
        sum(hits(bounds, times) for times in others) / len(others) if others else None
    )
    return {
        "stored": bool(m),
        "retrieved": actual,
        "expected_random": random_hit(len(available), m),
        "expected_other": placebo,
    }


def clip_selections(path, times, uids):
    file = read(path)
    if (
        file.get("times", times) != times
        or file["uids"] != uids
        or len(file["scores"]) != len(uids)
    ):
        raise ValueError("misaligned similarity archive")
    return {
        uid: {k: [times[j] for j in v] for k, v in choose(scores, times).items()}
        for uid, scores in zip(uids, file["scores"])
    }


def video_rows(root, key, gold):
    folder = root / "shards/s0"
    state = root / "states" / key
    banks = {}
    for name, digest in read(state / "metadata.json")["hashes"].items():
        if reader.sha(state / name) != digest:
            raise ValueError("state hash mismatch")
        banks[Path(name).stem] = bank(state / name)
    uids = [uid for uid, q in gold.items() if q["video"] == key]
    scores = {uid: read(folder / f"{uid}.json") for uid in uids}
    plan = {
        "raw16": ("raw", None),
        "compressed": ("compressed", None),
        "top": ("compressed", "top"),
        "strat": ("compressed", "strat"),
    }
    archives = {
        "compressed": clip_selections(
            folder / f"{key}.retrieval.json", banks["compressed"], uids
        )
    }
    if "nested" in scores[uids[0]]:
        if (
            reader.sha(state / "nested.mem")
            != read(state / "metadata.json")["nested"]["sha256"]
        ):
            raise ValueError("nested state changed")
        _, banks["nested"], _ = load_nested(state / "nested.mem", decode=False)
    for name in ["time", "novel", "nested"]:
        if name in scores[uids[0]]:
            plan[name] = (name, "strat")
            archives[name] = clip_selections(
                folder / f"{key}.{name}.retrieval.json", banks[name], uids
            )
    for uid, record in scores.items():
        for arm, (name, method) in plan.items():
            expected = banks["raw"] if method is None else archives[name][uid][method]
            if expected != record[arm]["times"]:
                raise ValueError((key, uid, arm))
    rows = []
    for uid, record in scores.items():
        bounds = gold[uid]["bounds"]
        if not bounds or bounds[1] - bounds[0] > 60:
            continue
        correct = {
            arm: "ABCD"[int(np.argmax(item["raw"]))] == gold[uid]["answer"]
            for arm, item in record.items()
        }
        for arm, (name, _) in plan.items():
            others = [scores[other][arm]["times"] for other in uids if other != uid]
            row = retrieval_stats(banks[name], record[arm]["times"], bounds, others)
            row.update(
                key=key,
                uid=uid,
                arm=arm,
                correct=correct[arm],
                text=correct["text"],
                raw16=correct["raw16"],
            )
            if name == "compressed":
                row.update(
                    ref=correct["ref16"], ref_hit=hits(bounds, record["ref16"]["times"])
                )
                if row["stored"] != row["ref_hit"]:
                    raise ValueError(
                        "reference control failed to cover a retained interval"
                    )
            rows.append(row)
    return rows


def summary(rows):
    def qa(group):
        return {
            "n": len(group),
            "correct": sum(r["correct"] for r in group),
            "text": sum(r["text"] for r in group),
            "raw16": sum(r["raw16"] for r in group),
            "ref16": sum(r["ref"] for r in group)
            if group and "ref" in group[0]
            else None,
        }

    missing = [r for r in rows if not r["stored"]]
    missed = [r for r in rows if r["stored"] and not r["retrieved"]]
    shown = [r for r in rows if r["retrieved"]]
    assert len(missing) + len(missed) + len(shown) == len(rows)
    paired = [r for r in rows if r["expected_other"] is not None]
    clustered = defaultdict(lambda: [0.0, 0])
    for row in paired:
        totals = clustered[row["key"]]
        totals[0] += row["retrieved"] - row["expected_other"]
        totals[1] += 1
    ci = None
    if len(clustered) >= 10:
        d = np.asarray(list(clustered.values()))
        rng = np.random.default_rng(1213)
        sims = d[rng.integers(len(d), size=(10000, len(d)))].sum(axis=1)
        ci = np.quantile(sims[:, 0] * 100 / sims[:, 1], [0.025, 0.975]).tolist()
    return {
        "total": qa(rows),
        "missing_from_memory": qa(missing),
        "missed_by_selection": qa(missed),
        "shown": qa(shown),
        "random_expected_hits": sum(r["expected_random"] for r in rows),
        "matched_questions": len(paired),
        "matched_videos": len(clustered),
        "matched_hits": sum(r["retrieved"] for r in paired),
        "other_expected_hits": sum(r["expected_other"] for r in paired),
        "matched_minus_other_95pp": ci,
    }


def diagnose(roots):
    videos = set()
    rows = []
    seen = set()
    for root in roots:
        if not read(root / "report.json")["complete"]:
            raise ValueError("incomplete")
        gold = read(root / "evaluation.json")
        if set(gold) & seen:
            raise ValueError("uid repeated")
        seen.update(gold)
        for key in read(root / "protocol.json")["keys"]:
            if key in videos:
                raise ValueError("video repeated")
            videos.add(key)
            rows.extend(video_rows(root, key, gold))
    by_arm = defaultdict(list)
    for row in rows:
        by_arm[row["arm"]].append(row)
    return {
        "at": reader.now(),
        "videos": len(videos),
        "questions": len(seen),
        "short_60s": {arm: summary(group) for arm, group in by_arm.items()},
        "rows": rows,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True, type=Path)
    series = ap.parse_args().series.resolve()
    paths = sorted(p.parent for p in (series / "qa").glob("batch-*/report.json"))
    if not paths:
        raise ValueError("no completed batches")
    d = diagnose(paths)
    write(series / "retrieval_audit.json", d)
    print(d["videos"], d["questions"])
    for name, v in d["short_60s"].items():
        print(
            name,
            *(
                v[k]["n"]
                for k in ("missing_from_memory", "missed_by_selection", "shown")
            ),
            round(v["other_expected_hits"], 2),
        )
