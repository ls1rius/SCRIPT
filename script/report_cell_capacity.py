"""Report the capacity-by-matching interaction and paired cell contrasts."""

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import log_softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_reference_mask import contrast
from script.run_cell_capacity import DESIGN, NEW, OLD, collect, read, reader, write
from script.run_equal_ties import tied
from script_core.clock_query import target
from script_core.order_cross import video_interval

ARMS = OLD + NEW
EFFECTS = {
    "interaction": {"k192": 1, "rotated": -1, "k64": -1, "rotated64": 1},
    "pair64": {"k64": 1, "rotated64": -1},
    "pair192": {"k192": 1, "rotated": -1},
    "shift": {"rotated": 1, "rotated64": -1},
    "capacity": {"k192": 1, "k64": -1},
    "index": {"proxy": 1, "k64": -1},
    "pixels": {"winner": 1, "proxy": -1},
    "repeat": {"k192": 1, "winner": -1},
    "winner_vs_64": {"winner": 1, "k64": -1},
}


def identities(values):
    assert (
        values["interaction"]
        == values["pair192"] - values["pair64"]
        == values["capacity"] - values["shift"]
    )
    assert values["capacity"] == sum(values[k] for k in ("index", "pixels", "repeat"))


def summary(rows, detail=False):
    return compare_arms(rows, detail, ARMS, EFFECTS, "interaction", identities)


def compare_arms(rows, detail, arms, effects, primary, check=None):
    totals = {k: sum(r["ok"][k] for r in rows) for k in arms}
    tests = {k: contrast(rows, v) for k, v in effects.items()}
    if check is not None:
        check({k: t["net"] for k, t in tests.items()})
    if detail:
        decisions = []
        for perm in itertools.permutations(range(4)):
            decisions.append(
                {
                    a: sum(
                        next(i for i in perm if i in r["tops"][a]) == r["gold"]
                        for r in rows
                    )
                    for a in arms
                }
            )
        assert decisions[0] == totals
        for k, weights in effects.items():
            diff = [sum(w * x[a] for a, w in weights.items()) for x in decisions]
            tests[k]["ties"] = {
                "min": min(diff),
                "max": max(diff),
                "positive": sum(x > 0 for x in diff),
                "mean": float(np.mean(diff)),
            }
            for field in ("logp", "margin"):
                values = [
                    sum(w * r[field][a] for a, w in weights.items()) for r in rows
                ]
                s = video_interval([r["key"] for r in rows], values)
                del s["per_video_sum"]
                tests[k][field] = s
    t = tests[primary]
    return {
        "n": len(rows),
        "totals": totals,
        "tests": tests,
        "passed": t["ci_pp"][0] > 0 and t["video_sign_flip_p"] < 0.05,
    }


def base_rows(data, sources):
    rows = []
    for k, qs in data.items():
        labels = read(sources[k] / "evaluation.json")
        for u, q in qs.items():
            assert labels[u]["video"] == k
            bounds = labels[u]["bounds"]
            z = q["selections"]
            hits = (
                {a: int(any(bounds[0] <= t < bounds[1] for t in z[a])) for a in ARMS}
                if bounds
                else None
            )
            changed = {
                a: 16 - len(set(z[a]) & set(z[b]))
                for a, b in (("proxy", "k64"), ("winner", "proxy"), ("k192", "winner"))
            }
            offset = [abs(x - y) for x, y in zip(z["proxy"], z["winner"], strict=True)]
            rows.append(
                {
                    "key": k,
                    "uid": u,
                    "clock": target(q["prompt"].split("(A)")[0].strip()) is not None,
                    "interval": bounds,
                    "hits": hits,
                    "changed": changed,
                    "offset": offset,
                }
            )
    assert sum(r["clock"] for r in rows) == 178
    return rows


def locations(root, data, sources, rows):
    hit = [dict(r, ok=r["hits"]) for r in rows if r["hits"] is not None]
    short = [r for r in hit if r["interval"][1] - r["interval"][0] <= 60]
    assert len(hit) == 1262 and len(short) == 900
    all_hits = summary(hit)
    assert [all_hits["totals"][a] for a in OLD] == [339, 386, 465, 271]
    result = {
        "at": reader.now(),
        "all": all_hits,
        "short": summary(short),
        "changed": {
            a: float(np.mean([r["changed"][a] for r in rows]))
            for a in rows[0]["changed"]
        },
        "seconds": np.quantile(
            [r["offset"] for r in rows], [0.5, 0.9, 0.95, 1]
        ).tolist(),
        "rows": rows,
    }
    path = root / "locations.json"
    if path.exists():
        assert read(path)["rows"] == rows
    else:
        write(path, result)
    print(
        result["all"]["totals"],
        result["short"]["totals"],
        result["changed"],
        result["seconds"],
        flush=True,
    )


def append_scores(root, data, sources, rows, design, new_arms):
    arms = OLD + new_arms
    byuid = {r["uid"]: r for r in rows}
    seen = set()
    gates = []
    for i in range(2):
        out = root / f"qa-{i}"
        reader.clean.verify(out)
        assert read(out / "control/queue_status.json")["state"] == "complete"
        assert read(out / "protocol.json")["design_sha"] == design
        folder = out / "shards/s0"
        gate = read(folder / "gate.json")
        assert max(gate["prefix_delta"], gate["direct_delta"]) <= 0.05
        gates.append(gate)
        cases = read(out / "cases.json")
        assert read(folder / "progress.json")["completed"] == sum(
            map(len, cases.values())
        )
        for key, qs in cases.items():
            d = sources[key]
            assert (out / "states" / key / "compressed.bin").resolve() == (
                d / "states" / key / "compressed.bin"
            ).resolve()
            labels = read(d / "evaluation.json")
            for u, q in qs.items():
                assert u not in seen and q["prompt"] == data[key][u]["prompt"]
                seen.add(u)
                r = byuid[u]
                gold = "ABCD".index(labels[u]["answer"])
                z = data[key][u]["selections"]
                old = read(d / "shards/s0" / (u + ".json"))
                new = read(folder / (u + ".json"))
                assert list(new) == list(q["selections"]) and set(new_arms) <= set(new)
                if "k16" in new:
                    assert new["k16"]["raw"] == old["k16"]["raw"]
                raw = {}
                same = {}
                for a in arms:
                    x = (old if a in OLD else new)[a]
                    assert x["times"] == z[a] and x["image_tokens"] == 1344
                    if a in new_arms:
                        assert z[a] == q["selections"][a]
                    raw[a] = x["raw"]
                    assert same.setdefault(tuple(z[a]), raw[a]) == raw[a]
                tops = {a: tied(x) for a, x in raw.items()}
                r.update(
                    gold=gold,
                    tops=tops,
                    ok={a: int(min(t) == gold) for a, t in tops.items()},
                    logp={a: float(log_softmax(x)[gold]) for a, x in raw.items()},
                    margin={
                        a: x[gold] - max(x[:gold] + x[gold + 1 :])
                        for a, x in raw.items()
                    },
                )
    assert seen == set(byuid)
    return gates


def report(root):
    data, sources = collect(root)
    rows = base_rows(data, sources)
    locations(root, data, sources, rows)
    gates = append_scores(root, data, sources, rows, DESIGN, NEW)
    all_qa = summary(rows, True)
    assert [all_qa["totals"][a] for a in OLD] == [447, 508, 535, 438]
    res = {
        "at": reader.now(),
        "design": DESIGN,
        "complete": True,
        "gates": gates,
        "rows": rows,
        "all": all_qa,
    }
    for tag, flag in [("clock", True), ("nonclock", False)]:
        res[tag] = summary([r for r in rows if r["clock"] == flag])
    write(root / "report.json", res)
    print(all_qa["totals"], all_qa["tests"]["interaction"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--mode", choices=["locations", "watch", "report"], default="report")
    a = p.parse_args()
    root = a.out.resolve()
    if a.mode == "locations":
        data, sources = collect(root)
        locations(root, data, sources, base_rows(data, sources))
    else:
        if a.mode == "watch":
            while True:
                status = [
                    read(root / f"qa-{i}" / "control/queue_status.json")["state"]
                    for i in range(2)
                ]
                if "failed" in status:
                    raise RuntimeError(status)
                if status == ["complete", "complete"]:
                    break
                time.sleep(15)
        report(root)
