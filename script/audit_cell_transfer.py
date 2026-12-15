"""Independent all-other-query localization controls, nested 64 and 192 slots."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.fit_slot_rank import banks
from script.run_cell_capacity import collect, read, reader, write
from script_core.online_retention import spread
from script_core.order_cross import video_interval

DESIGN = "49cb418ca2070dc1cd4bc91e1fdba8eb1953965ab73ee2089df307ed8c4250e9"
ARMS = ("k64", "proxy", "winner", "k192")


def indices(ticks, coarse, scores):
    fine = np.asarray(ticks, np.int64)
    base = np.asarray(coarse, np.int64)
    s = np.asarray(scores, dtype=float)
    if (
        fine.shape != (192,)
        or base.shape != (64,)
        or not np.all(np.diff(fine) > 0)
        or not np.all(np.diff(base) > 0)
        or not set(base) <= set(fine)
        or s.shape != (192,)
        or not np.isfinite(s).all()
    ):
        raise ValueError("invalid grid")
    anchors = np.searchsorted(fine, base)
    # Earlier cell gets the integer midpoint, first occurrence in ranking wins.
    split = (base[1:] + base[:-1]) // 2
    owners = np.searchsorted(split, fine, side="left")
    ranked = np.argsort(-s, kind="stable")
    _, first = np.unique(owners[ranked], return_index=True)
    winners = ranked[np.sort(first)[:16]]
    return {
        "k64": np.sort(anchors[np.argsort(-s[anchors], kind="stable")[:16]]),
        "proxy": np.sort(anchors[owners[winners]]),
        "winner": np.sort(winners),
        "k192": np.sort(ranked[:16]),
    }


def evaluate(key, uids, times, base, lists, labels):
    if len(uids) < 2:
        return []
    out = []
    for u in uids:
        if u not in labels:
            continue
        video, lo, hi = labels[u]
        stored = any(lo <= t < hi for t in times)
        group = (
            "common"
            if any(lo <= times[i] < hi for i in base)
            else "added"
            if stored
            else "absent"
        )
        row = {
            "key": video,
            "clip": key,
            "uid": u,
            "donors": len(uids) - 1,
            "group": group,
            "own": {},
            "other": {},
        }
        good = (times >= lo) & (times < hi)
        for a in ARMS:
            hits = {v: int(good[lists[v][a]].any()) for v in uids}
            row["own"][a] = hits.pop(u)
            row["other"][a] = sum(hits.values()) / len(hits)
        out.append(row)
    return out


def lv(root):
    data, source = collect(root)
    loc = {r["uid"]: r["hits"] for r in read(root / "locations.json")["rows"]}
    results = []
    for k, qs in data.items():
        d = source[k]
        g = read(d / "sources.json")[k]["grids"]
        z = read(
            Path(read(d / "protocol.json")["source"])
            / "qa"
            / d.name
            / "shards/s0"
            / (k + ".retrieval.json")
        )
        labels = {
            u: (k, *r["bounds"])
            for u, r in read(d / "evaluation.json").items()
            if r["bounds"]
        }
        t = np.array(g["k192"])
        anchors = np.array(g["k64"])
        lists = {}
        for u, scores in zip(z["uids"], z["scores"], strict=True):
            picks = indices(np.rint(t * 1000), np.rint(anchors * 1000), scores)
            assert all(
                t[pos].tolist() == qs[u]["selections"][a] for a, pos in picks.items()
            )
            lists[u] = picks
        rows = evaluate(k, list(qs), t, np.searchsorted(t, anchors), lists, labels)
        assert all(all(loc[r["uid"]][a] == r["own"][a] for a in ARMS) for r in rows)
        results.extend(rows)
    assert len(results) == 1262
    return results


def nlq(root):
    g = read(ROOT / read(root / "design.json")["input"] / "matches.json")["val"]
    labels = {r["id"]: (r["video"], r["lo"], r["hi"]) for r in g}
    old = {r["uid"]: r["hits"]["W8"] for r in read(root / "report.json")["rows"]}
    times = spread(532, 184) + list(range(532, 540))
    coarse = spread(532, 56) + list(range(532, 540))
    out = []
    seen = set()
    for k, us, _, t, scores in banks(root, False):
        assert np.array_equal(t, np.array(times) / 3)
        prior = read(root / "gpu-8" / "shards/s0" / (k + ".json"))["rows"]
        lists = {}
        for u, z in zip(us, scores, strict=True):
            picks = indices(times, coarse, z)
            chosen = np.asarray(times)[picks["k192"]]
            assert chosen.tolist() == prior[u]["end"]["times"]
            _, lo, hi = labels[u]
            assert old[u] == int(any(lo <= x / 3 < hi for x in chosen))
            lists[u] = picks
            seen.add(u)
        out.extend(evaluate(k, us, t, np.searchsorted(times, coarse), lists, labels))
    assert seen == set(labels) == set(old) and len(out) == 429
    return out


def summarize(rows):
    keys = [r["key"] for r in rows]
    out = {
        "n": len(rows),
        "videos": len(set(keys)),
        "clips": len({r["clip"] for r in rows}),
    }
    for name in ["own", "other", "paired"]:
        values = {
            a: np.array(
                [
                    r[name][a] if name != "paired" else r["own"][a] - r["other"][a]
                    for r in rows
                ]
            )
            for a in ARMS
        }
        totals = {a: float(z.sum()) for a, z in values.items()}
        result = {"totals": totals}
        for k, a, b in [
            ("capacity", "k192", "k64"),
            ("index", "proxy", "k64"),
            ("pixels", "winner", "proxy"),
            ("repeat", "k192", "winner"),
        ]:
            v = video_interval(keys, values[a] - values[b])
            del v["per_video_sum"]
            result[k] = v
        out[name] = result
    return out


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    output = {}
    for tag, rows in [
        ("lv", lv(ROOT / spec["source"])),
        ("nlq", nlq(ROOT / spec["nlq"])),
    ]:
        stats = {"all": summarize(rows)}
        for g in ["common", "added", "absent"]:
            subset = [r for r in rows if r["group"] == g]
            if subset:
                stats[g] = summarize(subset)
        output[tag] = {"stats": stats, "rows": rows}
        for group, r in stats.items():
            print(tag, group, r["n"], r["own"]["totals"], r["paired"]["capacity"])
    write(
        root / "report.json",
        {"at": reader.now(), "complete": True, "design": DESIGN, **output},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
