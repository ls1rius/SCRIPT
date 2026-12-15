"""Count paired evidence, all non-null versions, and actual top-16 localization."""

from pathlib import Path
import sys
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_change_dependency import (
    inputs,
    read,
    write,
    reader,
    transitions,
    DESIGN,
)
from script_core.lv_change_pairs import Paired, FULL, HEADER, trace_pair
from script_core.lv_change_evict import History

from script_core.lv_change_dependency import Dependency

ARMS = "HBEPMJ"
from script.report_mid_ties import inference
from script.audit_lv_answers import verify


def versions(store):
    rows = store.records()
    for j in range(5):
        value = 0
        sites = set()
        for i, r in enumerate(rows):
            if r["reset"] or r["state"][j] != value:
                if value:
                    yield sites
                value = r["state"][j]
                sites = set()
            if value and r["raw"][j] == rows[i - 1]["raw"][j] == value:
                sites.update([i - 1, i])
        if value:
            yield sites


def test(keys, delta):
    z = np.array(delta, int)
    t = inference(keys, z)
    verify(keys, z, 1, t)
    return dict(t, gain=int(sum(z > 0)), loss=int(sum(z < 0)))


def run(root):
    mix, dense, _ = inputs(root)
    cv = ROOT / read(root / "design.json")["source"]
    cp = ROOT / read(cv / "design.json")["source"]
    before = read(cv / "metrics.json")
    original = read(cv / "report.json")
    prior_events = {(r["k"], r["i"], r["field"]): r for r in original["events"]}
    originalhits = {r["u"]: r for r in original["rows"]}
    reference = read(cp / "report.json")
    anchors = {(r["k"], r["i"], r["field"]): r["H"] for r in reference["events"]}
    refhits = {r["u"]: r["H"] for r in reference["rows"]}
    seal = read(root / "sealed.json")
    assert seal["design"] == DESIGN and reader.sha(root / "metrics.json") == seal["sha"]
    cfg = read(dense / "design.json")
    base = ROOT / cfg["source"]
    assert reader.sha(base / "routes.json") == cfg["routes_sha"]
    routes = read(base / "routes.json")
    path = ROOT / cfg["labels"]
    assert (
        reader.sha(path)
        == "d227ab1da88c41138ccbd75bba82d706e84bab879f145f996f51fb1a95bd068d"
    )
    labels = {
        r["uid"]: r["interval"]
        for r in read(path)["rows"]
        if not r["clock"] and r["interval"]
    }
    prior = read(mix / "assignments.json")
    events = []
    rows = []
    logs = {}
    arms = "U" + ARMS
    for k, v in read(root / "metrics.json").items():
        banks = {}
        for a in ARMS:
            f = (
                (cp if a == "H" else cv if a == "B" else root)
                / "states"
                / (k + "_" + a)
            )
            assert reader.sha(f) == (before[k] if a == "B" else v)["sha"][a]
            banks[a] = (
                Paired if a == "H" else History if a == "B" else Dependency
            ).restore(f.read_bytes())
            assert banks[a].policy == a and banks[a].info[0]
        banks["U"] = banks["H"]
        masks = {a: obj.live_slots() for a, obj in banks.items()}
        masks["U"] = {i: j for i, j in masks["U"].items() if j < FULL}
        all_versions = list(versions(banks["H"]))
        counts = {"n": len(all_versions)}
        for a in arms:
            counts[a] = sum(not sites.isdisjoint(masks[a]) for sites in all_versions)
            counts[a + "_distinct"] = len(masks[a])
        logs[k] = counts
        switches = list(transitions(banks["H"]))
        ranks = {
            i: r
            for r, i in enumerate(sorted({e[1] for e in switches}, reverse=True), 1)
        }
        for field, i, x, y, _ in switches:
            row = dict(k=k, i=i, field=field)
            for a in arms:
                present = set(masks[a])
                row[a] = int(bool(x & present and y & present))
                if a == "U":
                    continue
                item = trace_pair(banks[a], field, i, images=True)
                assert item["cause"] == "replacement"
                for name, sites in [("old", x), ("new", y)]:
                    im = item[name]["image"]
                    want = max(sites & present, default=None)
                    assert (im["ordinal"] if im else None) == want
                    if im:
                        assert im["jpeg"][:2] == b"\xff\xd8"
            assert anchors[k, i, field] == row["H"]
            assert all(prior_events[k, i, field][a] == row[a] for a in "BE")
            row.update(rank=ranks[i], quintile=i * 5 // v["n"] + 1)
            events.append(row)
        f = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(f) == routes[k]["inputs"]
        with np.load(f) as z:
            ids, text = z["uids"].tolist(), z["text"]
        loc = {u: dict(k=k, u=u) for u in ids if u in labels}
        for a in arms:
            obj = banks[a]
            slots = [obj.slot(masks[a][i]) for i in sorted(masks[a])]
            ts = np.array([HEADER.unpack_from(s, 4)[0] for s in slots]) / 1000
            mat = np.stack([np.frombuffer(s[-768:], np.int8) for s in slots]).astype(
                float
            )
            sim = text.astype(float) @ mat.T / np.linalg.norm(mat, axis=1)
            for u, s in zip(ids, sim):
                if u not in loc:
                    continue
                lo, hi = labels[u]
                chosen = np.argsort(-s, kind="stable")[:16]
                if a == "U":
                    assert sorted(ts[chosen]) == sorted(prior[u]["times"]["U"])
                good = (lo <= ts) & (ts < hi)
                loc[u][a] = int(good[chosen].any())
                loc[u][a + "_stored"] = int(good.any())
        assert all(v["H"] == refhits[u] for u, v in loc.items())
        assert all(originalhits[u][a] == r[a] for u, r in loc.items() for a in "BE")
        rows.extend(loc.values())
    assert len(rows) == 1089 and len(events) == 6866
    stats = {a: sum(r[a] for r in events) for a in arms}
    loc = {
        a: sum(r[a] for r in rows) for a in list(arms) + [a + "_stored" for a in arms]
    }
    counts = sum((Counter(r) for r in logs.values()), Counter())
    assert (
        stats["U"] == 12
        and loc["U"] == 417
        and counts["n"] == 210576
        and counts["U"] == 27451
    )
    tests = {
        a: test([r["k"] for r in events], [r["J"] - r[a] for r in events])
        for a in "HBEPM"
    }
    groups = {}
    for r in events:
        for g in [
            "recent" if r["rank"] <= 5 else "middle" if r["rank"] <= 10 else "early",
            "q" + str(r["quintile"]),
        ]:
            c = groups.setdefault(g, Counter())
            c["n"] += 1
            for a in arms:
                c[a] += r[a]
    passed = (
        all(tests[a]["p"] < 0.05 and tests[a]["ci"][0] > 0 for a in "HB")
        and groups["early"]["J"] > groups["early"]["H"]
        and all(r["J"] >= r["H"] for r in events if r["rank"] <= 5)
    )
    secondary = {
        a: test([r["k"] for r in rows], [r[a] - r["U"] for r in rows]) for a in ARMS
    }
    comparison = {}
    for a, b in [
        ("P", "E"),
        ("M", "E"),
        ("J", "E"),
        ("J", "P"),
        ("J", "M"),
        ("J", "H"),
    ]:
        outcome = {}
        for field in ("object", "relation", "pose", "all", "recent"):
            subset = [
                r
                for r in events
                if field == "all"
                or r["field"] == field
                or field == "recent"
                and r["rank"] <= 5
            ]
            outcome[field] = dict(
                gain=sum(r[a] > r[b] for r in subset),
                loss=sum(r[a] < r[b] for r in subset),
            )
        comparison[a + b] = outcome
    print(stats, loc, groups["recent"], passed)
    write(
        root / "report.json",
        dict(
            design=DESIGN,
            sealed=reader.sha(root / "sealed.json"),
            stats=stats,
            loc=loc,
            versions=dict(counts),
            tests=tests,
            groups=groups,
            secondary=secondary,
            passed=passed,
            comparison=comparison,
            videos=logs,
            events=events,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
