"""Evaluate the field bundle locally, holding adjacent image ranks together."""

from pathlib import Path
import sys, time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_linked import (
    source,
    load,
    paths,
    read,
    write,
    reader,
    inference,
    inputs,
)
from script_core.lv_journal import CUTS, ROOM, SIZE
from script.audit_lv_linked import confirm

DESIGN = "d93eb1138b2ba37cfa9da73851591480432dcd93cef550ae45e7c0aef70b4e66"


def select(order, linked, values):
    tail = order[12:]
    pool = np.r_[tail[linked[tail]], tail[~linked[tail]]][:8]
    left, right = pool[::2], pool[1::2]
    delta = values[left] - values[right]
    choices = {
        "S": np.where(delta >= 0, left, right),
        "X": np.where(delta <= 0, left, right),
        "V": left,
    }
    return (
        pool,
        {a: np.r_[order[:12], v].tolist() for a, v in choices.items()},
        int((delta == 0).sum()),
    )


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    linked = ROOT / spec["linked"]
    assert (
        reader.sha(linked / "report.json") == spec["sha"]
        and reader.sha(linked / "design.json") == spec["cfg"]
    )
    ref = {r["uid"]: r for r in read(linked / "report.json")["rows"]}
    journal = source(linked)
    cfg = read(paths(journal) / "design.json")
    base = ROOT / cfg["source"]
    assert reader.sha(base / "routes.json") == cfg["routes_sha"]
    routes = read(base / "routes.json")
    labels = ROOT / cfg["labels"]
    assert (
        reader.sha(labels)
        == "d227ab1da88c41138ccbd75bba82d706e84bab879f145f996f51fb1a95bd068d"
    )
    iv = {r["uid"]: r["interval"] for r in read(labels)["rows"]}
    rows = []
    seconds = 0
    for k in read(journal / "metrics.json"):
        state = load(journal, k)
        path = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(path) == routes[k]["inputs"]
        with np.load(path) as z:
            text, uids = z["text"], z["uids"].tolist()
        start = time.process_time()
        stamps, keys, tags = inputs(state)
        codes = tags["L"]
        mask = codes.any(1)
        order = np.argsort(-(text @ keys.T), kind="stable")
        dots = text.astype(float) @ state.matrix().astype(float).T
        values = np.zeros((len(text), len(stamps)))
        for j, (lo, hi) in enumerate(zip(CUTS, CUTS[1:])):
            part = dots[:, lo:hi] - dots[:, lo + 1 : hi].mean(axis=1, keepdims=True)
            part[:, 0] = 0
            values += part[:, codes[:, j]]
        picks = [select(o, mask, v) for o, v in zip(order, values)]
        seconds += time.process_time() - start
        seq = state.images.read(state.images.data)
        links = confirm(state.records(), {m[0]: i for i, (m, p) in enumerate(seq)})["L"]
        assert np.array_equal(links, codes)
        raw = np.stack([np.frombuffer(p, np.int8, offset=ROOM) for _, p in seq]).astype(
            float
        )
        check = (text.astype(float) @ raw.T) / np.linalg.norm(raw, axis=1)
        for u, (pool, choices, ties), scores, sim in zip(
            uids, picks, check, dots, strict=True
        ):
            if u not in ref:
                continue
            r = ref[u]
            ranking = sorted(range(152), key=lambda i: -scores[i])
            assert ranking[:16] == r["ids"]["U"] and r["key"] == k
            first = ranking[:12]
            candidates = sorted(ranking[12:], key=lambda i: not links[i].any())[:8]
            assert (
                candidates == pool.tolist() and first + candidates[:4] == r["ids"]["G"]
            )

            def score(i):
                return sum(
                    sim[lo + v] - np.mean(sim[lo + 1 : hi])
                    for v, lo, hi in zip(links[i], CUTS, CUTS[1:])
                    if v
                )

            pairs = [candidates[j : j + 2] for j in range(0, 8, 2)]
            for a, fn in [("S", max), ("X", min)]:
                assert first + [fn(pair, key=score) for pair in pairs] == choices[a]
            assert choices["V"] == first + candidates[::2]
            lo, hi = iv[u]
            hits = {i for i, t in enumerate(stamps) if lo <= t / 1000 < hi}
            for a in "GU":
                choices[a] = r["ids"][a]
            result = {a: int(bool(hits.intersection(v))) for a, v in choices.items()}
            assert all(len(set(v)) == 16 for v in choices.values())
            assert all(result[a] == r[a] for a in "GU")
            rows.append(
                dict(
                    uid=u,
                    key=k,
                    ids=choices,
                    ties=ties,
                    fill=int((~mask[pool]).sum()),
                    stored=int(bool(hits)),
                    base=int(bool(hits.intersection(first))),
                    ceiling=int(bool(hits.intersection(first + candidates))),
                    **result
                )
            )
    assert len(rows) == len(ref) == len({r["uid"] for r in rows}) == 1089
    totals = {
        a: sum(r[a] for r in rows)
        for a in ["stored", "base", "ceiling", "fill", "ties", *"SXVGU"]
    }
    tests = {}
    for a in "XVUG":
        diff = np.array([r["S"] - r[a] for r in rows])
        tests[a] = dict(
            inference([r["key"] for r in rows], diff),
            gain=int(sum(diff > 0)),
            loss=int(sum(diff < 0)),
        )
    passed = all(tests[a]["p"] < 0.05 and tests[a]["ci"][0] > 0 for a in "XV")
    print(
        totals,
        seconds,
        {a: [t["gain"], t["loss"], t["p"], t["ci"]] for a, t in tests.items()},
    )
    write(
        root / "report.json",
        dict(
            design=DESIGN,
            bytes=SIZE,
            at=reader.now(),
            seconds=seconds,
            totals=totals,
            tests=tests,
            passed=passed,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
