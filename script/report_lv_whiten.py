"""Paired localization on the same sealed images at a fixed read budget."""

from pathlib import Path
import sys, time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_linked import source, paths, load, read, reader, write, inputs
from script.report_lv_change_pairs import test
from script_core.lv_whiten import transform, select

DESIGN = "f6a25993b5376cce4199aeae246d096bd8c4abe9fa2ea95573d5178c254518ab"


def data(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    linked = ROOT / spec["source"]
    assert reader.sha(linked / "report.json") == spec["sha"]
    src = source(linked)
    cfg = read(paths(src) / "design.json")
    base = ROOT / cfg["source"]
    assert reader.sha(base / "routes.json") == cfg["routes_sha"]
    routes = read(base / "routes.json")
    labels = ROOT / cfg["labels"]
    assert (
        reader.sha(labels)
        == "d227ab1da88c41138ccbd75bba82d706e84bab879f145f996f51fb1a95bd068d"
    )
    iv = {r["uid"]: r["interval"] for r in read(labels)["rows"]}
    ref = {r["uid"]: r for r in read(linked / "report.json")["rows"]}
    for k in read(src / "metrics.json"):
        bank = load(src, k)
        f = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(f) == routes[k]["inputs"]
        with np.load(f) as z:
            ids, text = z["uids"].tolist(), z["text"]
        yield bank, k, ids, text, ref, iv


def rank(bank, text):
    stamps, images, _ = inputs(bank)
    log = bank.records()
    i = np.searchsorted(log["ms"], stamps)
    assert np.array_equal(log["ms"][i], stamps)
    raw, state = log["raw"][i], log["state"][i]
    sim = text @ images.T
    order = np.argsort(-sim, axis=1, kind="stable")
    c = text.astype(float) @ images.astype(float).T
    c -= c.mean(axis=1, keepdims=True)
    choices = [dict(U=o[:16]) for o in order]
    for a, fields in [
        ("V", None),
        ("S", state),
        ("X", np.roll(state, 76, axis=0)),
        ("R", raw),
    ]:
        new = c @ transform(images, fields)
        for r, b, s in zip(choices, order, new, strict=True):
            r[a] = select(b, s)
            r[a + "16"] = select(b, s, 0)
    return stamps, choices, int(np.any(state, axis=1).sum())


def run(root):
    rows = []
    seconds = 0
    live = {}
    for bank, k, ids, text, ref, iv in data(root):
        start = time.process_time()
        stamps, choices, live[k] = rank(bank, text)
        seconds += time.process_time() - start
        for u, sets in zip(ids, choices, strict=True):
            if u not in ref:
                continue
            assert ref[u]["key"] == k and sets["U"].tolist() == ref[u]["ids"]["U"]
            lo, hi = iv[u]
            within = (lo <= stamps / 1000) & (stamps / 1000 < hi)
            n = {a: int(within[s].sum()) for a, s in sets.items()}
            assert bool(n["U"]) == ref[u]["U"]
            rows.append(
                dict(
                    uid=u,
                    key=k,
                    stored=int(within.sum()),
                    count=n,
                    ids={a: s.tolist() for a, s in sets.items()},
                )
            )
    assert len(live) == 83 and len(rows) == len({r["uid"] for r in rows}) == 1089
    summary = {}
    for a in rows[0]["count"]:
        v = [r["count"][a] for r in rows]
        summary[a] = dict(
            hit=sum(x > 0 for x in v),
            single=v.count(1),
            frames=sum(v),
            lost=sum(bool(r["stored"]) and not x for r, x in zip(rows, v)),
        )
    tests = {}
    for a, b in ["SU", "SV", "SX", "SR", "VU", "RU", "XU"] + [
        ("S16", a) for a in ["U", "V16", "X16", "R16"]
    ]:
        t = test(
            [r["key"] for r in rows],
            [int(r["count"][a] > 0) - int(r["count"][b] > 0) for r in rows],
        )
        tests[a + "_" + b] = t
    passed = all(
        tests["S_" + a]["ci"][0] > 0 and tests["S_" + a]["p"] < 0.05 for a in "UVX"
    )
    print(summary, passed, seconds)
    write(
        root / "report.json",
        dict(
            design=DESIGN,
            passed=passed,
            cpu=seconds,
            nonempty=live,
            summary=summary,
            tests=tests,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
