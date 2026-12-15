"""Audit sealed assignments before inference, and QA contrasts once both runs close."""

from pathlib import Path
import sys, argparse
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_mini_qa import read, write, reader, DESIGN, packets, frame
from script.report_lv_coupling import per_question, stat
from script.audit_lv_answers import verify
from script_core.lv_mini import LOG, SIZE, STRIDE, ROOM, COUNT, META, HEADER


def check(root, only):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    mini = ROOT / cfg["mini"]
    full = ROOT / cfg["full"]
    assert reader.sha(full / "design.json") == cfg["full_design"]
    assert reader.sha(mini / "report.json") == cfg["mini_sha"]
    local = ROOT / read(mini / "design.json")["local"]
    dense = ROOT / read(local / "design.json")["continuous"]
    base = ROOT / read(dense / "design.json")["source"]
    d = root / "7b"
    old = full / "7b"
    assert read(d / "reference.json") == read(old / "reference.json")
    assert read(d / "protocol.json")["model"] == read(old / "protocol.json")["model"]
    jobs, previous = [read(p / "queries.json") for p in (d, old)]
    c, pr = [read(p / "candidates.json") for p in (d, old)]
    assert set(c) == set(pr) and len(c) == 1096
    assigned = {}
    refs = {r["uid"]: r for r in read(mini / "report.json")["rows"]}
    assert len(refs) == 1089
    differences = []
    labels = {
        r["uid"]: r["interval"]
        for r in read(ROOT / read(dense / "design.json")["labels"])["rows"]
    }
    for k, v in read(mini / "metrics.json").items():
        path = d / "banks" / ("mini_" + k)
        assert reader.sha(path) == v["sha"]
        b = path.read_bytes()
        assert len(b) == SIZE
        _, time, entries = packets(path)
        pairs = []
        for j in range(COUNT):
            off = LOG + META.size + STRIDE * j
            i = int.from_bytes(b[off : off + 4], "little")
            ms, n = HEADER.unpack_from(b, off + 4)
            assert ms / 1000 == time[j] and entries[j] == (path, off + 12, n)
            pairs.append((i, ms / 1000, np.frombuffer(b, np.int8, 768, off + 4 + ROOM)))
        ids, t, x = map(np.array, zip(*sorted(pairs)))
        with np.load(dense / "gpu/shards/s0" / (k + ".npz")) as z:
            assert np.array_equal(t, z["ts"][ids] / 1000) and np.array_equal(
                x, z["keys"][ids]
            )
        x = x.astype(float)
        x /= np.linalg.norm(x, axis=1)[:, None]
        with np.load(base / "gpu/shards/s0" / (k + ".npz")) as z:
            for u, vec in zip(z["uids"].tolist(), z["text"]):
                if u not in c:
                    continue
                job = jobs["mini_" + k][u]
                pu = previous["journal_" + k][u]
                assert job["prompt"] == pu["prompt"]
                f = pu["views"][pr[u]["aliases"]["U"]]
                assert f == job["views"][c[u]["aliases"]["F"]]
                a = job["views"]["D"]
                scores = x @ vec
                order = np.argsort(-scores, kind="stable")
                alt = sorted(t[order[:16]].tolist())
                if alt != a:
                    interval = labels[u]
                    hit = lambda seq: (
                        None
                        if interval is None
                        else int(any(interval[0] <= tt < interval[1] for tt in seq))
                    )
                    differences.append(
                        dict(
                            uid=u,
                            removed=sorted(set(a) - set(alt)),
                            added=sorted(set(alt) - set(a)),
                            gap=float(scores[order[15]] - scores[order[16]]),
                            hit32=hit(a),
                            hit64=hit(alt),
                        )
                    )
                if u in refs:
                    r = refs[u]
                    assert a == sorted(r["times"]["D"]) and f == sorted(r["times"]["F"])
                    assert r["small"] <= r["dense"]
                assigned[u] = (k, a, f)
    assert len(assigned) == 1096
    audit = dict(n=len(assigned), float64_differences=differences)
    if only:
        print(audit)
        write(root / "assignment_check.json", audit)
        return
    for p in (d, old):
        assert (
            read(p / "control/queue_status.json")["state"] == "complete"
            and read(p.parent / "report.json")["complete"]
        )
        assert read(p / "shards/s0/gate.json")["delta"] <= 0.05
        reader.clean.verify(p)
    eq = ROOT / read(ROOT / cfg["source"] / "design.json")["eq"]
    gold = {r["uid"]: r["gold"] for r in read(eq / "7b_report.json")["rows"]}
    keys = []
    vals = {a: [] for a in "DFU"}
    for u, (k, a, f) in assigned.items():
        keys.append(k)
        v = read(d / "shards/s0" / (u + ".json"))
        old_v = read(old / "shards/s0" / (u + ".json"))[pr[u]["aliases"]["U"]]
        views = dict(D=v["D"], F=v[c[u]["aliases"]["F"]], U=old_v)
        assert len({r["tokens"] for r in views.values()}) == 1
        for name, r in views.items():
            assert r["presentation"] == (a if name == "D" else f)
            votes = per_question(r, gold[u], None)[0]
            top = np.flatnonzero(np.array(r["original"]) == max(r["original"]))
            assert votes[:24].sum() == (24 // len(top) if gold[u] in top else 0)
            vals[name].append(votes)
    y = {a: np.array(v) for a, v in vals.items()}
    totals = {a: float(v[:, :24].sum() / 24) for a, v in y.items()}
    for a, v in totals.items():
        assert read((full if a == "U" else root) / "report.json")["totals"][a] == v
    tests = {}
    for a, b in ("DF", "DU", "FU"):
        delta = y[a] - y[b]
        r = stat(keys, delta)
        verify(keys, delta[:, :24].sum(1), 24, r["mean_rule"])
        verify(keys, delta[:, 0], 1, r["bf16"])
        verify(keys, delta[:, -1], 1, r["projection"])
        tests[a + b] = r
    passed = all(
        r["ci"][0] > 0 and r["p"] < 0.05
        for r in [tests[k]["mean_rule"] for k in ["DF", "DU"]]
    )
    write(
        root / "cross.json",
        dict(complete=True, passed=passed, totals=totals, tests=tests, **audit),
    )
    print(totals, passed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--assignments-only", action="store_true")
    args = p.parse_args()
    check(args.root, args.assignments_only)
