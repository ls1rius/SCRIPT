"""Conditional sensitivity to two balanced donor directions per video."""

import argparse
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_rotation import distribution, read, reader, rotate, write

DESIGN = "daf329f86857deba27ffa1e6f9fa9feb55a1f8a5be133310c2363acaec36e639"
NAMES = (("mid", "compact"), ("donor64", "donor_compact"), ("inv_mid", "inv_compact"))


def mixture(groups):
    if not groups or any(len(g) != 2 for g in groups):
        raise ValueError("two directions required per video")
    r = distribution(groups)
    hist = r["hist"]
    assert r["assignments"] == 1 << len(groups)
    r.update(
        all_backward=sum(g[1] for g in groups),
        support=[min(hist), max(hist)],
        positive=sum(v for k, v in hist.items() if k > 0) / r["assignments"],
    )
    return r


def comparisons(row, which):
    m, c = NAMES[which]
    a = row["mid"] - row[m]
    b = row["compact"] - row[c]
    return {
        "mid_match": a,
        "compact_match": b,
        "donor_change": row[c] - row[m],
        "interaction": b - a,
    }


def hit(interval, t):
    if not interval:
        return None
    a, b = interval
    return int(any(a <= stamp < b for stamp in t))


def category(z):
    if None in z:
        return "unknown", "missing"
    assert len(z) == 8
    contrast = z[1] - z[0] - z[3] + z[2] + z[5] - z[4] - z[7] + z[6]
    return ("none" if sum(z) == 0 else "all" if sum(z) == 8 else "mixed"), str(contrast)


def recover(seq, step):
    # inverse[u] is own[pred(u)], hence own[u] = inverse[succ(u)].
    if set(seq) != set(step) or set(step.values()) != set(step) or len(seq) < 3:
        raise ValueError("invalid assignment")
    own = {u: seq[step[u]] for u in step}
    forward = {u: own[step[u]] for u in step}
    return own, forward


def frames(src, ann):
    jobs = read(src / "32b/queries.json")
    videos = defaultdict(dict)
    for u, r in ann.items():
        videos[r["key"]][u] = {}
    prev = ROOT / read(src / "design.json")["source"]
    bank = {}
    for part in ("32b-0", "32b-1"):
        path = prev / part / "queries.json"
        reader.clean.verify(path.parent)
        assert read(path.parent / "control/queue_status.json")["state"] == "complete"
        q = read(path)
        q.pop("_control64")
        assert not bank.keys() & q.keys()
        bank.update(q)
    assert set(bank) == set(videos) and len(bank) == 83
    for k, group in videos.items():
        step = rotate(k, group)
        for i, arm in enumerate(NAMES[0]):
            job = jobs[arm + "_video_" + k]
            seq = {u: job[arm + "_" + u]["views"]["inverse"] for u in group}
            own, forward = recover(seq, step)
            for u in group:
                assert job[arm + "_" + u]["prompt"] == bank[k][u]["prompt"]
                if i:
                    assert own[u] == bank[k][u]["views"]["compact"]
                    assert forward[u] == bank[k][u]["views"]["donor_compact"]
                for names, lists in zip(NAMES, [own, forward, seq], strict=True):
                    times = lists[u]
                    assert len(times) == 16 and times == sorted(set(times))
                    group[u][names[i]] = hit(ann[u]["interval"], times)
                if not i and ann[u]["interval"]:
                    assert group[u]["mid"] == ann[u]["hits"]["k64"]
                    assert group[u]["donor64"] == ann[u]["hits"]["rotated64"]
    return videos


def calc(videos, scores):
    per = defaultdict(list)
    by_hit = defaultdict(Counter)
    by_change = defaultdict(Counter)
    edges = []
    for k, group in videos.items():
        step = rotate(k, group)

        def compare(u, which, key=k):
            assert scores[u]["key"] == key
            return comparisons(scores[u]["value"], which)

        totals = [Counter(), Counter()]
        for u, v in step.items():
            a, b = compare(u, 1), compare(v, 2)
            totals[0].update(a)
            totals[1].update(b)
            status, change = category(
                [
                    group[q][arm]
                    for q, i in ((u, 1), (v, 2))
                    for names in (NAMES[0], NAMES[i])
                    for arm in names
                ]
            )
            z = {"edges": 1, **{m: (a[m] + b[m]) / 2 for m in a}}
            by_hit[status].update(z)
            by_change[change].update(z)
            edges.append(
                {
                    "key": k,
                    "u": u,
                    "v": v,
                    "hit_group": status,
                    "change": change,
                    "interaction": z["interaction"],
                }
            )
        for name in totals[0]:
            per[name].append([t[name] for t in totals])
    mixes = {k: mixture(v) for k, v in per.items()}
    for tab in (by_hit, by_change):
        for m, r in mixes.items():
            assert sum(v[m] for v in tab.values()) == r["mean"]
    return {
        "allocation": mixes,
        "coverage": by_hit,
        "hit_change": by_change,
        "edges": edges,
    }


def run(root, watch):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    src = ROOT / spec["source"]
    labels = ROOT / spec["labels"]
    assert (
        reader.sha(src / "design.json") == spec["sha"]
        and reader.sha(labels) == spec["labels_sha"]
    )
    ann = {r["uid"]: r for r in read(labels)["rows"]}
    videos = frames(src, ann)
    print("checked schedules", len(videos), len(ann), flush=True)
    if watch:
        while not (src / "report.json").exists():
            if read(src / "32b/control/queue_status.json")["state"] == "failed":
                raise RuntimeError("inverse stopped")
            time.sleep(15)
    parent = read(src / "report.json")
    assert parent["complete"] and parent["design"] == spec["sha"]
    result = {}
    for field in ("ok", "fp"):
        scores = {
            r["uid"]: {"key": r["key"], "value": r[field]} for r in parent["rows"]
        }
        assert scores.keys() == ann.keys() and len(scores) == 1274
        out = calc(videos, scores)
        stats = parent["stats"][field]
        for key, tag in (
            ("observed", "forward"),
            ("all_backward", "inverse"),
            ("mean", "average"),
        ):
            assert (
                out["allocation"]["interaction"][key]
                == stats[tag + "_interaction"]["net"]
            )
        result[field] = out
        print(
            field, {k: v["central95"] for k, v in out["allocation"].items()}, flush=True
        )
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "design": DESIGN,
            "complete": True,
            "parent": reader.sha(src / "report.json"),
            "fields": result,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    run(a.out.resolve(), a.watch)
