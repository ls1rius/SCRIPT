"""Compare query selectors on verified pre-end-of-stream LVBench memories."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_jitter import (
    CHUNKS,
    HEADER,
    PHASES,
    RecentKey8,
    jitter,
    read,
    reader,
    write,
)
from script.report_reference_mask import contrast
from script.run_recent_replica import CHUNKS as PARTS
from script.run_recent_replica import PHASES as FIXED
from script_core.gap_floor import certified
from script_core.gap_floor import select as full
from script_core.online_retention import spread
from script_core.suffix_coverage import dominates, select

DESIGN = "46a9eda6ec5d4777fc92aa6043a0bbb03db3fdfbd901328792da1e0ce8f9f164"
PHASE_MAP = {"pilot": (FIXED[0], FIXED[-1]), "replica": FIXED, "jitter": PHASES}
PART_MAP = {"pilot": ("",), "replica": tuple(PARTS), "jitter": CHUNKS}
LABELS = ("early", "middle", "late")
METHODS = ("anchor", "global", "full", "coordinate", "suffix")


def banks(spec):
    for group, parts in PART_MAP.items():
        for part in parts:
            for w in (8, 32):
                d = ROOT / spec["sources"][group] / part / f"gpu-{w}"
                reader.clean.verify(d)
                assert (
                    read(d / "control/queue_status.json")["state"] == "complete"
                    and read(d / "protocol.json")["reserve"] == w
                )
                folder = d / "shards/s0"
                for key, c in read(d / "cases.json").items():
                    if not c["asks"]:
                        continue
                    archived = read(folder / (key + ".json"))
                    assert c["asks"].keys() == archived["rows"].keys()
                    for u, q in c["asks"].items():
                        for phase, offset in PHASE_MAP[group]:
                            stop = q["start"] + offset
                            path = folder / key / f"{stop}.bin"
                            assert reader.sha(path) == archived["hashes"][path.name]
                            blob = path.read_bytes()
                            bank = RecentKey8.restore(blob, w)
                            assert (
                                bank.n == stop
                                and not bank.pending
                                and bank.dump() == blob
                                and len(blob) <= 2**20
                            )
                            ts = np.array(
                                [
                                    HEADER.unpack_from(v)[0]
                                    for v in bank.entries.values()
                                ]
                            )
                            assert np.array_equal(ts // 1000, list(bank.entries))
                            score = archived["rows"][u][phase]
                            assert (
                                stop >= 192
                                and score["n"] == stop
                                and len(score["scores"]) == len(ts) == 192
                            )
                            item = {
                                "group": group,
                                "part": part,
                                "key": key,
                                "uid": u,
                                "phase": phase,
                                "w": w,
                                "stop": stop,
                                "bytes": len(blob),
                                "hash": archived["hashes"][path.name],
                            }
                            yield (
                                item,
                                ts,
                                np.asarray(score["scores"], float),
                                score["times"],
                            )


def retrieve(t, z, span, w):
    n = span // 1000
    coarse = spread(n - w, 64 - w) + list(range(n - w, n))
    idx = np.searchsorted(t // 1000, coarse)
    assert np.array_equal(t[idx] // 1000, coarse)
    a = np.sort(idx[np.argsort(-z[idx], kind="stable")[:16]])
    picks = {"anchor": a, "global": np.sort(np.argsort(-z, kind="stable")[:16])}
    cost = {}
    steps = {}
    for name in METHODS[2:]:
        st = time.process_time_ns()
        x, num = full(t, span, z, a) if name == "full" else select(t, span, z, a, name)
        cost[name] = (time.process_time_ns() - st) / 1e6
        steps[name] = num
        assert certified(t[x], t[a], span) and z[x].sum() >= z[a].sum() - 1e-10
        if name != "full":
            assert (x >= a).all()
        picks[name] = x
    cert = {name: dominates(t[j], t[a], span) for name, j in picks.items()}
    assert cert["suffix"] and cert["anchor"]
    if w == 32:
        picks["uniform"] = np.array([160 + round(i * 31 / 15) for i in range(16)])
    return {
        "ticks": {name: t[j].tolist() for name, j in picks.items()},
        "steps": steps,
        "cpu": cost,
        "valid": cert,
        "score": {name: float(z[j].sum()) for name, j in picks.items()},
        "changed": {name: len(set(j) - set(a)) for name, j in picks.items()},
    }


def choose(root, spec):
    dest = root / "choices.json"
    if dest.exists():
        raise FileExistsError(dest)
    rows = []
    for r, t, z, prior in banks(spec):
        out = retrieve(t, z, r["stop"] * 1000, r["w"])
        assert [x / 1000 for x in out["ticks"]["global"]] == prior
        rows.append({**r, **out})
        if len(rows) % 100 == 0:
            print(len(rows), r["group"], r["part"], flush=True)
    assert len(rows) == 2 * (2 * 111 + 3 * (164 + 281))
    write(dest, {"at": reader.now(), "design": DESIGN, "rows": rows})
    write(root / "selection.json", {"sha": reader.sha(dest), "at": reader.now()})


def summarize(rows):
    names = list(rows[0]["ok"])
    totals = {a: sum(r["ok"][a] for r in rows) for a in names}
    results = {a: contrast(rows, {"suffix": 1, a: -1}) for a in names if a != "suffix"}
    primary = results["full"]
    return {
        "n": len(rows),
        "totals": totals,
        "tests": results,
        "passed": primary["ci_pp"][0] > 0 and primary["video_sign_flip_p"] < 0.05,
        "violate": {a: sum(not r["valid"][a] for r in rows) for a in METHODS},
        "changed": {
            a: float(np.mean([r["changed"][a] for r in rows])) for a in METHODS
        },
        "score": {a: float(np.mean([r["score"][a] for r in rows])) for a in METHODS},
        "cpu_ms": {
            a: np.quantile([r["cpu"][a] for r in rows], [0.5, 0.95]).tolist()
            for a in METHODS[2:]
        },
    }


def compare(rows):
    phases = {p: [r for r in rows if r["phase_name"] == p] for p in LABELS}
    by_time = {p: summarize(sub) for p, sub in phases.items() if sub}
    paired = {}
    for r in rows:
        p = r["phase_name"]
        if p == "middle":
            continue
        y = paired.setdefault(r["uid"], {"key": r["key"], "ok": {}})
        assert y["key"] == r["key"] and p + "_full" not in y["ok"]
        y["ok"].update({p + "_" + a: v for a, v in r["ok"].items()})
    assert len(paired) == len(phases["early"]) == len(phases["late"])
    by_time["interaction"] = contrast(
        list(paired.values()),
        {"early_suffix": 1, "early_full": -1, "late_suffix": -1, "late_full": 1},
    )
    return by_time


def report(root, spec):
    path = root / "choices.json"
    assert reader.sha(path) == read(root / "selection.json")["sha"]
    rows = read(path)["rows"]
    labels = {r["uid"]: r for r in read(ROOT / spec["labels"])["rows"]}
    prior = {}
    for g, p in spec["sources"].items():
        s = read(ROOT / p / "report.json")
        assert s["complete"]
        prior[g] = {r["uid"]: r for r in s["rows"]}
    assert len(set().union(*[set(x) for x in prior.values()])) == 556
    for r in rows:
        g, u, p, w = r["group"], r["uid"], r["phase"], r["w"]
        old = prior[g][u]
        label = labels[u]
        lo, hi = label["interval"]
        assert not label["clock"] and label["key"] == old["key"] == r["key"]
        assert (
            r["stop"]
            == hi + (jitter(u) if g == "jitter" else 30) + dict(PHASE_MAP[g])[p]
        )
        r["phase_name"] = (
            "early"
            if p in ("R0", "E30")
            else "late"
            if p in ("R568", "L600")
            else "middle"
        )
        r["ok"] = {}
        for name, ticks in r["ticks"].items():
            assert (
                ticks == sorted(set(ticks))
                and len(ticks) == 16
                and ticks[-1] < r["stop"] * 1000
            )
            hit = int(any(lo <= x / 1000 < hi for x in ticks))
            if name == "global" or (name == "uniform" and g == "jitter"):
                a = p + "_" + (f"W{w}" if name == "global" else name)
                assert (
                    old["times"][a] == [x / 1000 for x in ticks]
                    and old["hits"][a] == hit
                )
            r["ok"][name] = hit
    stats = {}
    for cohort in ("jitter", "fixed", "pilot", "replica"):
        stats[cohort] = {}
        for w in (8, 32):
            subset = [
                r
                for r in rows
                if r["w"] == w
                and (
                    r["group"] != "jitter"
                    if cohort == "fixed"
                    else r["group"] == cohort
                )
            ]
            stats[cohort][str(w)] = compare(subset)
            print(cohort, w, stats[cohort][str(w)]["early"]["totals"])
    supported = all(stats[g]["32"]["early"]["passed"] for g in ("jitter", "fixed"))
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "design": DESIGN,
            "rows": rows,
            "stats": stats,
            "supported": supported,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["choose", "report"])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    root = a.out.resolve()
    assert reader.sha(root / "design.json") == DESIGN
    (choose if a.cmd == "choose" else report)(root, read(root / "design.json"))
