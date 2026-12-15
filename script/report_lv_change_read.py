"""Overlap between proxy category replacements, evidence availability and real questions."""

from pathlib import Path
from collections import Counter
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_lv_change_spare import (
    inputs,
    read,
    reader,
    write,
    Spare,
    HEADER,
    FULL,
    transitions,
)


from script.report_lv_change_pairs import test
from time import process_time


def select(order, small, times, pairs, blind=False):
    rank = {i: j for j, i in enumerate(order)}
    anchors = set(order[:12])
    options = []
    for x, y in pairs:
        if bool(x & anchors) == bool(y & anchors):
            continue
        if y & anchors:
            x, y = y, x
        a = min(x & anchors, key=rank.get)
        b = min(y, key=rank.get)
        options.append((rank[a], rank[b], y))
    out = {a: set(anchors) for a in "PCN"}
    used = 0
    for ia, ib, other in sorted(options, key=lambda z: z[:2]):
        if len(out["P"]) == 16:
            break
        if other & out["P"]:
            continue
        used += 1
        a, b = order[ia], order[ib]
        out["P"].add(b)
        if blind:
            a = order[used - 1]
        cand = [i for i in order if i not in out["N"] and (i in small) == (b in small)]
        out["N"].add(min(cand, key=lambda i: abs(times[i] - times[a])))
    for i in order:
        if len(out["P"]) == 16:
            break
        out["P"].add(i)
    for arm in "CN":
        for group in (small, set(order) - small):
            need = len(group & out["P"]) - len(group & out[arm])
            assert need >= 0
            out[arm].update([i for i in order if i in group - out[arm]][:need])
        assert len(out[arm] & small) == len(out["P"] & small)
    out["T"] = set(order[:16])
    assert all(len(z) == 16 and anchors <= z for z in out.values())
    return out, used


def run(dest, anchor=False):
    d = read(dest / "design.json")
    root = ROOT / d["source"]
    assert reader.sha(root / "archive.sha") == d["archive"]
    ref = {r["u"]: r["S"] for r in read(root / "overlap.json")["rows"]}
    _, prior, dense, _ = inputs(root)
    cfg = read(dense / "design.json")
    base = ROOT / cfg["source"]
    assert reader.sha(base / "routes.json") == cfg["routes_sha"]
    routes = read(base / "routes.json")
    labels = ROOT / cfg["labels"]
    assert (
        reader.sha(labels)
        == "d227ab1da88c41138ccbd75bba82d706e84bab879f145f996f51fb1a95bd068d"
    )
    iv = {
        r["uid"]: r["interval"]
        for r in read(labels)["rows"]
        if not r["clock"] and r["interval"]
    }
    assert reader.sha(root / "metrics.json") == read(root / "sealed.json")["sha"]
    rows = []
    cpu = 0
    for k, v in read(root / "metrics.json").items():
        path = root / "states" / (k + "_S")
        assert reader.sha(path) == v["sha"]["S"]
        f = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(f) == routes[k]["inputs"]
        with np.load(f) as z:
            ids, text = z["uids"].tolist(), z["text"].astype(float)
        start = process_time()
        bank = Spare.restore(path.read_bytes())
        slots = bank.live_slots()
        live = set(slots)
        si = sorted(live)
        small = {i for i in live if slots[i] >= FULL}
        times = {i: bank.at(i)[0] / 1000 for i in si}
        events = [
            (bank.at(i)[0] / 1000, x & live, y & live)
            for _, i, x, y, _ in transitions(bank)
            if x & live and y & live
        ]
        pairs = [(x, y) for _, x, y in events]
        keys = np.stack(
            [np.frombuffer(bank.slot(slots[i])[-768:], np.int8) for i in si]
        ).astype(float)
        scores = text @ keys.T / np.linalg.norm(keys, axis=1)
        choices = [
            select(
                [si[j] for j in np.argsort(-line, kind="stable")], small, times, pairs
            )
            for line in scores
        ]
        if anchor:
            for line, (sets, used) in zip(scores, choices, strict=True):
                order = [si[j] for j in np.argsort(-line, kind="stable")]
                blind, n = select(order, small, times, pairs, blind=True)
                assert n == used
                sets["B"] = blind["N"]
        cpu += process_time() - start
        for u, (sets, used) in zip(ids, choices, strict=True):
            if u not in iv:
                continue
            lo, hi = iv[u]
            r = dict(k=k, u=u, added=used)
            for a, s in sets.items():
                r[a] = dict(
                    ids=sorted(map(int, s)),
                    small=len(s & small),
                    hit=any(lo <= times[i] < hi for i in s),
                    pair=any(lo <= t < hi and x & s and y & s for t, x, y in events),
                )
            assert (
                r["T"]["ids"] == ref[u]["ids"]
                and r["T"]["pair"] == ref[u]["read"]
                and r["T"]["hit"] == ref[u]["hit"]
            )
            rows.append(r)
    assert len(rows) == len({r["u"] for r in rows}) == 1089
    if anchor:
        old = {r["u"]: r for r in read(dest / "report.json")["rows"]}
        assert all(
            {a: x for a, x in r.items() if a != "B"} == old[r["u"]] for r in rows
        )
        tests = {
            m: test(
                [r["k"] for r in rows], [int(r["N"][m]) - int(r["B"][m]) for r in rows]
            )
            for m in ("pair", "hit")
        }
        passed = (
            tests["pair"]["p"] < 0.05
            and tests["pair"]["ci"][0] > 0
            and tests["hit"]["net"] >= 0
        )
        print(tests, passed)
        write(
            dest / "anchor.json",
            dict(
                design=reader.sha(dest / "anchor_design.json"),
                tests=tests,
                passed=passed,
                rows=rows,
            ),
        )
        return
    totals = {
        a: {m: sum(r[a][m] for r in rows) for m in ("hit", "pair", "small")}
        for a in "PCNT"
    }
    comparisons = {
        a: {
            m: test(
                [r["k"] for r in rows], [int(r["P"][m]) - int(r[a][m]) for r in rows]
            )
            for m in ("hit", "pair")
        }
        for a in "CNT"
    }
    passed = (
        all(
            comparisons[a]["pair"]["p"] < 0.05 and comparisons[a]["pair"]["ci"][0] > 0
            for a in "CN"
        )
        and totals["P"]["hit"] >= totals["T"]["hit"]
    )
    print(totals, passed)
    write(
        dest / "report.json",
        dict(
            design=reader.sha(dest / "design.json"),
            cpu=cpu,
            added=Counter(r["added"] for r in rows),
            totals=totals,
            tests=comparisons,
            passed=passed,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), anchor=sys.argv[2:] == ["--anchor"])
