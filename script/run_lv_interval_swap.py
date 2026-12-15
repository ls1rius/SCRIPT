"""Exchange target and control frames within frozen matched retrievals, offline only."""

from pathlib import Path
import argparse, sys
from itertools import permutations
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_protect_qa import (
    reader,
    read,
    write,
    work,
    freeze,
    LEASE,
    packets as wide,
    frame as mini_frame,
)
from script.run_lv_linked_qa import packets as linked, frame as large_frame
from script.run_lv_mini_qa import packets as mini
from script.audit_lv_interval_credit import load, sha, inference, verify

ENTRY = "script/run_lv_interval_swap.py"
DESIGN = "b088c8300fb51bcd8b595b492c77880f6efea38c4530bab491e98ffaab0fc69c"


def packets(path):
    return {"index": linked, "journal": linked, "wide": wide, "mini": mini}[
        path.name.split("_")[0]
    ](path)


def frame(ref):
    if not isinstance(ref, tuple):
        return ref
    return (large_frame if ref[0].name.startswith("journal_") else mini_frame)(ref)


def exchange(h, m, iv):
    lo, hi = iv
    assert all(len(v) == 16 and v == sorted(set(v)) for v in (h, m))
    target = {t for t in h if lo <= t < hi}
    assert target and not any(lo <= t < hi for t in m)
    displaced = set(
        sorted(set(m) - set(h), key=lambda t: (min(abs(t - s) for s in target), t))[
            : len(target)
        ]
    )
    assert len(displaced) == len(target)
    d = sorted((set(h) - target) | displaced)
    r = sorted((set(m) - displaced) | target)
    assert sorted(d + r) == sorted(h + m)
    return dict(H=h, M=m, D=d, R=r), len(target)


def inputs(root):
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    assert sha(src / "selection.json") == cfg["selection"]
    assert sha(ROOT / "script/audit_lv_interval_credit.py") == cfg["script"]
    selected = read(src / "selection.json")["pairs"]["pooled"]["first"]
    labels = ROOT / "workdirs/online-cell-capacity-20261213-r1/locations.json"
    assert (
        sha(labels)
        == "d227ab1da88c41138ccbd75bba82d706e84bab879f145f996f51fb1a95bd068d"
    )
    iv = {r["uid"]: r["interval"] for r in read(labels)["rows"]}
    arms = read(src / "design.json")["arms"]
    data = {name: load(name, a) for name, a in arms.items()}
    dirs = {
        d
        for _, rows in data.values()
        for _, v in rows.values()
        for _, _, d in v.values()
    }
    old = {d: read(d / "queries.json") for d in dirs}
    for d in dirs:
        reader.clean.verify(d)
    gate = data["evicted"][0]
    g = next(iter(old[gate]))
    jobs = {g: {"anchor": old[gate][g]["anchor"]}}
    banks = {g: gate / "banks" / g}
    candidates = {}
    for u, (n, _, name, k, a, b) in selected.items():
        key = {
            "evicted": "index_",
            "lv-linked": "journal_",
            "lv-diverse": "mini_",
            "lv-protect": "wide_",
        }[name] + k
        _, v = data[name][1][u]
        views, nt = exchange(v[a][0], v[b][0], iv[u])
        assert len(set(views["H"]) - set(views["M"])) == n
        owners = {}
        for seq, arm, d in v.values():
            path = d / "banks" / key
            assert banks.setdefault(key, path).resolve() == path.resolve(strict=True)
            owners.setdefault(tuple(seq), [str(d.relative_to(ROOT)), arm])
        prompts = {old[d][key][u]["prompt"] for _, _, d in v.values()}
        assert len(prompts) == 1
        fresh = {}
        alias = {}
        for code, seq in views.items():
            if tuple(seq) not in owners:
                fresh[code] = seq
                owners[tuple(seq)] = ["new", code]
            alias[code] = owners[tuple(seq)]
        if fresh:
            jobs.setdefault(key, {})[u] = dict(prompt=prompts.pop(), views=fresh)
        candidates[u] = dict(
            key=k, bank=key, store=name, n=nt, aliases=alias, views=views
        )
    assert len(candidates) == 217
    banks = {k: banks[k] for k in jobs}
    return jobs, banks, candidates, read(gate / "reference.json")


def effect(rows):
    result = {}
    for name, coef, scale in [
        ("target", [1, -1, -1, 1], 48),
        ("context", [1, -1, 1, -1], 48),
        ("interaction", [1, 1, -1, -1], 24),
        ("observed", [1, -1, 0, 0], 24),
        ("remove", [1, 0, -1, 0], 24),
        ("rescue", [0, -1, 0, 1], 24),
    ]:
        z = np.array([[r["scores"][a] for a in "HMDR"] for r in rows]) @ coef
        keys = [r["key"] for r in rows]
        t = inference(keys, z)
        verify(keys, z, 1, t)
        result[name] = dict(
            n=len(rows),
            net=t["net"] / scale,
            pp=t["pp"] / scale,
            ci=[x / scale for x in t["ci"]],
            p=t["p"],
        )
    return result


def report(root):
    d = root / "7b"
    reader.clean.verify(d)
    jobs, banks, c, ref = inputs(root)
    assert (
        jobs == read(d / "queries.json")
        and c == read(d / "candidates.json")
        and ref == read(d / "reference.json")
    )
    assert all(v.resolve() == (d / "banks" / k).resolve() for k, v in banks.items())
    truth = ROOT / "workdirs/online-equal-scale-20261213-r1/7b_report.json"
    assert (
        sha(truth) == "f1eb80fee7ddbda5182d3ab600b576c3c0b8828f68ad6abd3268838582ef14c9"
    )
    gold = {r["uid"]: r["gold"] for r in read(truth)["rows"]}
    sources = {
        d if s == "new" else ROOT / s
        for v in c.values()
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
    rows = []
    for u, v in c.items():
        scores = {}
        tokens = set()
        for a, (s, b) in v["aliases"].items():
            p = d if s == "new" else ROOT / s
            r = read(p / "shards/s0" / (u + ".json"))[b]
            assert r["presentation"] == v["views"][a] and r["image_tokens"] == 1344
            tokens.add(r["tokens"])
            x = r["original"]
            assert len(x) == 4 and np.isfinite(x).all()
            scores[a] = sum(
                max(order, key=x.__getitem__) == gold[u]
                for order in permutations(range(4))
            )
        assert len(tokens) == 1
        rows.append(
            dict(uid=u, key=v["key"], store=v["store"], n=v["n"], scores=scores)
        )
    groups = {"all": rows, "one": [r for r in rows if r["n"] == 1]}
    for store in sorted({r["store"] for r in rows}):
        groups[store] = [r for r in rows if r["store"] == store]
    stats = {k: effect(g) for k, g in groups.items()}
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
