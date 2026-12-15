"""Control display position when replacing one target in two retrieval contexts."""

from pathlib import Path
import sys, argparse
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_interval_swap import (
    packets,
    frame,
    read,
    write,
    reader,
    work,
    freeze,
    LEASE,
    sha,
    effect,
    load,
)

ENTRY = "script/run_lv_interval_fixed.py"
DESIGN = "da1685cc82eb416b7caeeb9cb39d3dba6a0fec454d56cbe0326fa8ab920b2425"


def substitute(v, t, s):
    w = v.copy()
    w[w.index(t)] = s
    return w


def choose(views, iv, times):
    h, r = views["H"], views["R"]
    lo, hi = iv
    (t,) = [i for i in h if lo <= i < hi]
    assert [i for i in r if lo <= i < hi] == [t]
    (old,) = set(views["D"]) - set(h)
    assert set(views["M"]) - set(r) == {old}
    opts = []
    for s in times:
        if lo <= s < hi:
            continue
        d = substitute(h, t, s)
        m = substitute(r, t, s)
        if all(sorted(set(x)) == x for x in (d, m)):
            opts.append((s != old, abs(t - s), s))
    if not opts:
        return None
    changed, dist, s = min(opts)
    return dict(
        views=dict(H=h, R=r, D=substitute(h, t, s), M=substitute(r, t, s)),
        target=t,
        old=old,
        control=s,
        changed=changed,
        distance=dist,
        options=len(opts),
    )


def inputs(root):
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    d = src / "7b"
    for f, k in [
        (d / "candidates.json", "candidates"),
        (d / "frozen_hashes.json", "frozen"),
        (src / "positions.json", "position"),
    ]:
        assert sha(f) == cfg[k]
    reader.clean.verify(d)
    frozen = read(d / "candidates.json")
    spec = read(ROOT / read(src / "design.json")["source"] / "design.json")
    data = {name: load(name, a) for name, a in spec["arms"].items()}
    paths = {
        p
        for _, rows in data.values()
        for _, v in rows.values()
        for _, _, p in v.values()
    }
    old = {p: read(p / "queries.json") for p in paths}
    for p in paths:
        reader.clean.verify(p)
    labels = ROOT / "workdirs/online-cell-capacity-20261213-r1/locations.json"
    assert (
        sha(labels)
        == "d227ab1da88c41138ccbd75bba82d706e84bab879f145f996f51fb1a95bd068d"
    )
    iv = {r["uid"]: r["interval"] for r in read(labels)["rows"]}
    prior = read(d / "queries.json")
    gate = next(iter(prior))
    jobs = {gate: {"anchor": prior[gate]["anchor"]}}
    banks = {gate: d / "banks" / gate}
    ids = {}
    times = {}
    for u, c in frozen.items():
        if c["n"] != 1:
            continue
        k = c["bank"]
        views = data[c["store"]][1][u][1]
        p = next(iter(views.values()))[2]
        link = p / "banks" / k
        if k not in times:
            times[k] = packets(link)[1]
        assert all(
            (s / "banks" / k).resolve() == link.resolve() for _, _, s in views.values()
        )
        meta = choose(c["views"], iv[u], times[k])
        ids[u] = meta
        if meta is None:
            continue
        owners = {
            tuple(seq): [str(srcdir.relative_to(ROOT)), arm]
            for seq, arm, srcdir in views.values()
        }
        prompts = {old[s][k][u]["prompt"] for _, _, s in views.values()}
        if u in prior.get(k, {}):
            assert (d / "banks" / k).resolve() == link.resolve()
            rec = prior[k][u]
            prompts.add(rec["prompt"])
            for a, seq in rec["views"].items():
                owners[tuple(seq)] = [str(d.relative_to(ROOT)), a]
        assert len(prompts) == 1
        fresh = {}
        aliases = {}
        for a, seq in meta["views"].items():
            if tuple(seq) not in owners:
                assert a in "DM"
                owners[tuple(seq)] = ["new", a]
                fresh[a] = seq
            aliases[a] = owners[tuple(seq)]
        if fresh:
            jobs.setdefault(k, {})[u] = dict(prompt=prompts.pop(), views=fresh)
            banks[k] = link
        meta.update(key=c["key"], bank=k, store=c["store"], aliases=aliases)
    assert len(ids) == 207
    return jobs, banks, ids, read(d / "reference.json")


def report(root):
    src = ROOT / read(root / "design.json")["source"]
    prev = read(src / "report.json")
    assert prev["complete"]
    earlier = {r["uid"]: r for r in prev["rows"]}
    d = root / "7b"
    reader.clean.verify(d)
    jobs, banks, ids, ref = inputs(root)
    assert (
        jobs == read(d / "queries.json")
        and ids == read(d / "candidates.json")
        and ref == read(d / "reference.json")
    )
    assert all((d / "banks" / k).resolve() == p.resolve() for k, p in banks.items())
    truth = ROOT / "workdirs/online-equal-scale-20261213-r1/7b_report.json"
    assert (
        sha(truth) == "f1eb80fee7ddbda5182d3ab600b576c3c0b8828f68ad6abd3268838582ef14c9"
    )
    gold = {r["uid"]: r["gold"] for r in read(truth)["rows"]}
    rows = []
    sources = {
        d if s == "new" else ROOT / s
        for v in ids.values()
        if v
        for s, _ in v["aliases"].values()
    }
    for p in sources:
        assert read(p / "control/queue_status.json")["state"] == "complete"
        assert read(p / "shards/s0/gate.json")["delta"] <= 0.05
        assert read(p / "protocol.json")["model"] == read(d / "protocol.json")["model"]
        assert (
            read(p / "shards/s0/progress.json")["completed"]
            == read(p / "protocol.json")["questions"]
        )
    for u, v in ids.items():
        if not v:
            continue
        scores = {}
        tokens = set()
        for a, (s, b) in v["aliases"].items():
            p = d if s == "new" else ROOT / s
            r = read(p / "shards/s0" / (u + ".json"))[b]
            assert r["presentation"] == v["views"][a] and r["image_tokens"] == 1344
            tokens.add(r["tokens"])
            x = r["original"]
            assert len(x) == 4 and np.isfinite(x).all()
            scores[a] = 24 // x.count(max(x)) if x[gold[u]] == max(x) else 0
            if a in "HR" or not v["changed"]:
                assert scores[a] == earlier[u]["scores"][a]
        assert len(tokens) == 1
        rows.append(dict(uid=u, key=v["key"], scores=scores, changed=v["changed"]))
    stats = {}
    for name, g in [("all", rows), ("changed", [r for r in rows if r["changed"]])]:
        stats[name] = effect(g)
        stats[name + "_prior"] = effect([earlier[r["uid"]] for r in g])
    main = stats["all"]["target"]
    write(
        root / "report.json",
        dict(
            complete=True,
            design=DESIGN,
            stats=stats,
            rows=rows,
            passed=main["ci"][0] > 0 and main["p"] < 0.05,
        ),
    )
    print(stats["all"])


def prepare(root):
    jobs, banks, candidates, reference = inputs(root)
    d = root / "7b"
    (d / "banks").mkdir(parents=True)
    for k, p in banks.items():
        (d / "banks" / k).symlink_to(p.resolve(strict=True))
    for f, o in [
        ("queries", jobs),
        ("candidates", candidates),
        ("reference", reference),
    ]:
        write(d / (f + ".json"), o)
    write(
        d / "protocol.json",
        {
            "at": reader.now(),
            "size": "7b",
            "lease": LEASE["7b"],
            "questions": sum(map(len, jobs.values())),
            "model": str(reader.MODEL_7B),
        },
    )
    freeze(d, design=DESIGN)
    print("ready", len(candidates), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    d = a.out.resolve()
    assert reader.sha(d / "design.json") == DESIGN
    if a.cmd == "prepare":
        prepare(d)
    elif a.cmd == "report":
        report(d)
    elif a.cmd == "supervise":
        assert a.gpu
        reader.ROOT = d / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = LEASE["7b"]
        reader.supervise(d, list(a.gpu))
    else:
        reader.MODEL = reader.MODEL_7B
        assert str(reader.MODEL) == read(d / "protocol.json")["model"]
        work(
            d,
            per_gpu="18GiB",
            reference=read(d / "reference.json"),
            archive_loader=packets,
            decode_frame=frame,
        )
