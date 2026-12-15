"""Compare latest recoverable support with latest-only and matched controls."""

from pathlib import Path
import sys, time
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_journal import paths, read, write, reader, Journal
from script_core.lv_linked_read import rank, inputs
from script.report_mid_ties import inference

DESIGN = "c9dbd17c8f017d53fb56b6e27bdfecb80f719185d333850edc727fc64425d123"


def source(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    src = ROOT / spec["source"]
    assert reader.sha(src / "design.json") == spec["sha"]
    return src


def load(src, k):
    p = src / "states" / k
    assert reader.sha(p) == read(src / "verified" / (k + ".json"))["sha"]
    return Journal.restore(p.read_bytes())


def audit_one(state):
    stamps, _, out = inputs(state)
    lookup = {int(t): i for i, t in enumerate(stamps)}
    rows = state.records()
    expected = {a: np.zeros_like(out[a]) for a in out}
    versions = 0
    for j in range(5):
        old = 0
        for i, row in enumerate(rows):
            value = int(row["state"][j])
            if old != value or row["reset"]:
                if value:
                    versions += 1
                old = value
                found = None
                recent = None
            if not value:
                continue
            if (
                i
                and not row["reset"]
                and rows[i - 1]["raw"][j] == row["raw"][j] == value
            ):
                recent = lookup.get(int(row["ms"]), lookup.get(int(rows[i - 1]["ms"])))
                if recent is not None:
                    found = recent
            if (
                i == len(rows) - 1
                or rows[i + 1]["reset"]
                or rows[i + 1]["state"][j] != value
            ):
                for a, x in [("L", found), ("M", recent)]:
                    if x is not None:
                        assert expected[a][x, j] == 0
                        expected[a][x, j] = value
    counts = dict(versions=versions)
    for a in expected:
        np.testing.assert_array_equal(expected[a], out[a])
        counts[a] = int(np.count_nonzero(out[a]))
        counts[a + "_eligible"] = int(np.any(out[a], axis=1).sum())
    return counts


def availability(root, partial):
    src = source(root)
    keys = sorted(p.stem for p in (src / "verified").glob("*.json"))
    assert keys and (partial or len(keys) == 83)
    counts = Counter()
    details = {}
    for k in keys:
        detail = audit_one(load(src, k))
        details[k] = detail
        counts.update(detail)
    print(len(keys), counts, flush=True)
    write(
        root / ("partial.json" if partial else "availability.json"),
        dict(at=reader.now(), counts=dict(counts), videos=details),
    )


def run(root):
    src = source(root)
    cfg = read(paths(src) / "design.json")
    base = ROOT / cfg["source"]
    assert reader.sha(base / "routes.json") == cfg["routes_sha"]
    routes = read(base / "routes.json")
    anchor = read(src / "report.json")
    assert anchor["complete"]
    ref = {r["uid"]: r for r in anchor["rows"]}
    labels = {r["uid"]: r["interval"] for r in read(ROOT / cfg["labels"])["rows"]}
    keys = read(src / "metrics.json")
    assert len(keys) == 83
    cpu = 0.0
    rows = []
    for k in keys:
        state = load(src, k)
        p = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(p) == routes[k]["inputs"]
        with np.load(p) as z:
            text, uids = z["text"], z["uids"].tolist()
        start = time.process_time()
        choices, stamps, eligible = rank(state, text)
        cpu += time.process_time() - start
        for uid, selected in zip(uids, choices, strict=True):
            if uid not in ref:
                continue
            assert ref[uid]["key"] == k
            lo, hi = labels[uid]
            hit = lambda x: int(any(lo <= s / 1000 < hi for s in x))
            row = dict(uid=uid, key=k, ids={}, direct={}, reachable={})
            for a, (idx, n) in selected.items():
                row["ids"][a] = idx.tolist()
                row["direct"][a] = n
                row[a] = hit(stamps[idx])
                if a in "LM":
                    row["reachable"][a] = hit(stamps[eligible[a]])
            assert (
                sorted((stamps[selected["U"][0]] / 1000).tolist())
                == ref[uid]["selected"]["U"]
            )
            assert row["U"] == ref[uid]["U"]
            rows.append(row)
    assert len(rows) == len(ref) == len({r["uid"] for r in rows}) == 1089
    totals = {a: sum(r[a] for r in rows) for a in "LMXGU"}
    detail = {
        a: dict(
            eligible_hit=sum(r["reachable"][a] for r in rows),
            direct=sum(r["direct"][a] for r in rows),
        )
        for a in "LM"
    }
    tests = {}
    for a in "MXGU":
        delta = np.array([r["L"] - r[a] for r in rows])
        overlap = [len(set(r["ids"]["L"]) & set(r["ids"][a])) for r in rows]
        tests[a] = dict(
            inference([r["key"] for r in rows], delta),
            changed=sum(x < 16 for x in overlap),
            common=float(np.mean(overlap)),
            gain=int(sum(delta > 0)),
            loss=int(sum(delta < 0)),
        )
    passed = all(tests[a]["p"] < 0.05 and tests[a]["ci"][0] > 0 for a in "MX")
    write(
        root / "report.json",
        dict(
            at=reader.now(),
            complete=True,
            passed=passed,
            design=DESIGN,
            cpu=cpu,
            totals=totals,
            detail=detail,
            tests=tests,
            rows=rows,
        ),
    )
    print(totals, detail, tests)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    partial = sys.argv[2:] == ["partial"]
    availability(root, partial)
    if not partial:
        run(root)
