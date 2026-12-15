"""Descriptive, mutually exclusive bottlenecks of recovering a live confirmation."""

import sys
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_lv_path import predict, guard, read, write, reader
from script.report_lv_linked_pairs import DESIGN


def run(root, qa):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    linked = ROOT / spec["linked"]
    assert reader.sha(linked / "report.json") == spec["sha"]
    records = {r["uid"]: r for r in read(linked / "report.json")["rows"]}
    slots = {r["uid"]: r for r in read(root / "report.json")["rows"]}
    assert slots.keys() == records.keys()
    d = qa / "7b"
    cfg = read(qa / "design.json")
    assert ROOT / cfg["linked"] == linked
    candidates = read(d / "candidates.json")
    out = {}
    for uid, c in candidates.items():
        if uid not in slots:
            out[uid] = "untimed"
            continue
        s, r = slots[uid], records[uid]
        assert c["key"] == s["key"] == r["key"]
        l, m = (r["reachable"][a] for a in "LM")
        assert l >= m
        if s["base"]:
            g = "first12"
        elif not s["stored"]:
            g = "absent"
        elif not l:
            g = "unlinked"
        elif m:
            g = "last"
        else:
            g = "older_only"
        if g == "older_only":
            assert not r["M"]
        out[uid] = g
    assert len(out) == 1096
    frozen = root / "strata.json"
    if not frozen.exists():
        assert not (qa / "report.json").exists()
        write(
            frozen,
            dict(
                at=reader.now(), assignments=out, sha=reader.sha(root / "report.json")
            ),
        )
        return
    assert (
        read(frozen)["assignments"] == out
        and reader.sha(root / "report.json") == read(frozen)["sha"]
    )
    report = guard(d)
    reader.clean.verify(d)
    eq = ROOT / read(ROOT / cfg["source"] / "design.json")["eq"]
    gold = {r["uid"]: r["gold"] for r in read(eq / "7b_report.json")["rows"]}
    groups = defaultdict(list)
    for uid, g in out.items():
        groups[g].append(uid)
    stats = {}
    for g, ids in groups.items():
        choices = []
        changed = 0
        for uid in ids:
            views = read(d / "shards/s0" / (uid + ".json"))
            names = candidates[uid]["aliases"]
            changed += int(names["L"] != names["M"])
            choices.append([predict(views[names[a]], gold[uid]) for a in "LMXU"])
        arr = np.array(choices)
        correct = arr == np.array([gold[u] for u in ids])[:, None, None]
        stats[g] = dict(
            n=len(ids),
            changed=changed,
            LM_flips=float((arr[:, 0] != arr[:, 1]).sum() / 24),
            hits={a: sum(records[u][a] for u in ids if u in records) for a in "LMXU"},
            totals={a: float(correct[:, i].sum() / 24) for i, a in enumerate("LMXU")},
        )
    for a in "LMXU":
        assert np.isclose(
            sum(x["totals"][a] for x in stats.values()), report["totals"][a]
        )
        assert (
            sum(x["hits"][a] for x in stats.values())
            == read(linked / "report.json")["totals"][a]
        )
    write(
        root / "funnel.json", dict(report=reader.sha(qa / "report.json"), stats=stats)
    )
    for g, v in stats.items():
        print(g, v)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
