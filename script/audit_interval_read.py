"""Evaluate a coverage-optimal Bayesian decision against matched rank and diversity controls."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_recent_replica import exact
from script.report_reference_mask import contrast
from script.run_nlq_transfer import read, reader, write
from script_core.interval_read import gains, hit_mass, posterior, solve
from script_core.recent_key8 import RecentKey8
from script_core.spaced_readout import suppress

DESIGN = "3268c24ff3c05624f83c662b53a9b46182d64a217f4dceac445e5e1c5dabda14"


def choices(s, hist, blind):
    w = posterior(s, hist)
    ids, opt = solve(w, 16)
    assert abs(opt - hit_mass(w, ids)) < 1e-10
    sets = {
        "dp": ids,
        "raw": sorted(np.argsort(-s, kind="stable")[:16].tolist()),
        "marginal": sorted(np.argsort(-gains(w)[0], kind="stable")[:16].tolist()),
        "nms": suppress(s, list(range(192))),
        "centers": list(range(5, 192, 12)),
        "blind": blind,
    }
    masses = {a: hit_mass(w, v) for a, v in sets.items()}
    assert all(
        len(v) == 16 and sorted(set(v)) == v and 0 <= v[0] and v[-1] < 192
        for v in sets.values()
    )
    assert max(masses.values()) <= opt + 1e-10
    return sets, masses


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    base = ROOT / read(root / "design.json")["source"]
    cfg = read(base / "design.json")
    input_root = ROOT / cfg["input"]
    split = read(input_root / "matches.json")
    train = split["train"]
    test = split["val"]
    assert len(train) == 1067 and len(test) == 444
    assert not {r["video"] for r in train} & {r["video"] for r in test}
    ts = RecentKey8(8).sites(540)
    hist = Counter(sum(r["lo"] <= i / 3 < r["hi"] for i in ts) for r in train)
    missing = hist.pop(0, 0)
    assert missing + sum(hist.values()) == len(train)
    blind, _ = solve(posterior(np.zeros(192), hist), 16)
    src = base / "gpu-8"
    assert read(src / "control/queue_status.json")["state"] == "complete"
    reader.clean.verify(src)
    bank = src / "shards/s0"
    rows = {}
    for k, c in read(src / "cases.json").items():
        f = bank / k / "540.bin"
        rec = read(bank / f"{k}.json")
        assert rec["hashes"][f.name] == reader.sha(f)
        assert list(RecentKey8.restore(f.read_bytes(), 8).entries) == ts
        for u in c["asks"]:
            z = rec["rows"][u]["end"]
            sels, masses = choices(np.array(z["scores"]), hist, blind)
            assert [ts[j] for j in sels["raw"]] == z["times"]
            rows[u] = {"clip": k, "ids": sels, "mass": masses}
    assert len(rows) == 444
    write(
        root / "readouts.json",
        {
            "histogram": {str(k): v for k, v in sorted(hist.items())},
            "uncovered_train": missing,
            "slots": ts,
            "rows": rows,
        },
    )
    for q in test:
        u = q["id"]
        r = rows[u]
        assert q["clip"] == r["clip"]
        r["key"] = q["video"]
        r["uid"] = u
        r["ok"] = {
            a: int(any(q["lo"] <= ts[i] / 3 < q["hi"] for i in v))
            for a, v in r["ids"].items()
        }
    prior = {r["uid"]: r for r in read(base / "report.json")["rows"]}
    paired = []
    next_bounds = {q["id"]: (q["lo"], q["hi"]) for q in test}
    for u, r in rows.items():
        assert r["ok"]["raw"] == prior[u]["hits"]["W8"]
        v = prior[u]["donor"]
        if v != u:
            donor = rows[v]
            positive = {
                i
                for i, t in enumerate(ts)
                if next_bounds[u][0] <= t / 3 < next_bounds[u][1]
            }
            paired.append(
                {
                    "key": r["key"],
                    "ok": {
                        "own": r["ok"]["dp"],
                        "other": int(bool(positive.intersection(donor["ids"]["dp"]))),
                    },
                }
            )
    arms = list(next(iter(rows.values()))["ids"])
    totals = {a: sum(r["ok"][a] for r in rows.values()) for a in arms}
    tests = {
        a: contrast(list(rows.values()), {"dp": 1, a: -1}) for a in arms if a != "dp"
    }
    net = Counter()
    for r in rows.values():
        net[r["key"]] += r["ok"]["dp"] - r["ok"]["raw"]
    assert tests["raw"]["video_sign_flip_p"] == exact(list(net.values()))
    result = {
        "complete": True,
        "at": reader.now(),
        "n": len(rows),
        "totals": totals,
        "tests": tests,
        "donor": contrast(paired, {"own": 1, "other": -1}),
        "net_drop_one": [
            sum(net.values()) - max(net.values()),
            sum(net.values()) - min(net.values()),
        ],
        "mass": {a: sum(r["mass"][a] for r in rows.values()) / len(rows) for a in arms},
        "rows": list(rows.values()),
    }
    write(root / "report.json", result)
    print(totals, tests["raw"], result["donor"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
