"""Read matched 16-frame selections from one sealed Wide store."""

from pathlib import Path
import argparse, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_mini_qa import (
    reader,
    read,
    write,
    work,
    freeze,
    LEASE,
    frame,
    packets as prior_packets,
    LOG,
    META,
    ROOM,
    HEADER,
)
from script.report_lv_protect import select, sources, source, Wide, DESIGN as PRIOR
from script.shift_lv_protect import masks, rebuild

ENTRY = "script/run_lv_protect_qa.py"
DESIGN = "f976fd680ef53ce4b42c3f48eca166dd91f6675ab06682420af5b6aac45bfd0f"
ARMS = "WHVSX"


def packets(path):
    if path.name.startswith("index_"):
        return prior_packets(path)
    assert path.stat().st_size == Wide.size
    times, images = [], []
    with path.open("rb") as f:
        for i in range(460):
            off = LOG + META.size + i * Wide.stride + 4
            f.seek(off)
            ms, n = HEADER.unpack(f.read(8))
            assert 0 < n <= ROOM - 8
            times.append(ms / 1000)
            images.append((path, off + 8, n))
    return 460, times, images


def inputs(root):
    cfg = read(root / "design.json")
    loc = ROOT / cfg["source"]
    assert reader.sha(loc / "report.json") == cfg["sha"]
    assert reader.sha(loc / "design.json") == PRIOR
    hh = ROOT / read(loc / "design.json")["source"]
    assert reader.sha(hh / "metrics.json") == read(hh / "sealed.json")["metrics"]
    assert reader.sha(hh / "sealed.json") == read(hh / "report.json")["sealed"]
    assert reader.sha(hh / "report.json") == read(loc / "design.json")["sha"]
    _, _, rs = sources(hh)
    _, _, _, src = source(rs)
    routes = read(src / "routes.json")
    prev = ROOT / cfg["baseline"] / "7b"
    assert reader.sha(prev / "queries.json") == cfg["queries_sha"]
    prior = read(prev / "queries.json")
    gate = next(iter(prior))
    jobs = {gate: prior[gate]}
    banks = {gate: prev / "banks" / gate}
    candidates = {}
    expected = {r["uid"]: r["times"] for r in read(loc / "report.json")["rows"]}
    for k, v in read(hh / "metrics.json").items():
        key = "wide_" + k
        path = hh / "states" / k
        vec = src / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(path) == v["sha"] and reader.sha(vec) == routes[k]["inputs"]
        bank = Wide.restore(path.read_bytes())
        assert bank.info[0]
        with np.load(vec) as z:
            ids, q = z["uids"].tolist(), z["text"]
        times, chosen = select(bank, q)
        _, ts, images = packets(path)
        assert sorted(ts) == times.tolist() and frame(images[0]).size == (336, 196)
        state = masks(bank, sorted(range(460), key=bank.ordinal))["S"]
        shifted = np.roll(state, (230, 230), (0, 1))
        for uid, (seq, _) in zip(ids, chosen, strict=True):
            if uid not in prior.get("mini_" + k, {}):
                continue
            add = [j for j in seq["W"] if j not in seq["H"]]
            assert set(rebuild(seq["H"], add, state)) == set(seq["SU"])
            seq["X"] = rebuild(seq["H"], add, shifted)
            aliases, owners, views = {}, {}, {}
            for a, b in zip(ARMS, ("W", "H", "VU", "SU", "X")):
                seqtime = times[seq[b]].tolist()
                if uid in expected and b != "X":
                    assert seqtime == expected[uid][b]
                t = tuple(sorted(seqtime))
                assert len(t) == len(set(t)) == 16
                aliases[a] = owners.setdefault(t, a)
                if aliases[a] == a:
                    views[a] = list(t)
            jobs.setdefault(key, {})[uid] = dict(
                prompt=prior["mini_" + k][uid]["prompt"], views=views
            )
            banks[key] = path
            candidates[uid] = dict(key=k, aliases=aliases)
    assert len(candidates) == 1096 and set(expected) <= set(candidates)
    return jobs, banks, candidates, read(prev / "reference.json")


def report(root):
    from script.report_lv_coupling import per_question, stat
    from script.audit_lv_answers import verify

    cfg = read(root / "design.json")
    baseline = ROOT / cfg["baseline"]
    old = baseline / "7b"
    d = root / "7b"
    for p in [d]:
        reader.clean.verify(p)
        assert read(p / "control/queue_status.json")["state"] == "complete"
        assert (
            read(p / "shards/s0/progress.json")["completed"]
            == read(p / "protocol.json")["questions"]
        )
        assert read(p / "shards/s0/gate.json")["delta"] <= 0.05
    assert read(old / "protocol.json")["model"] == read(d / "protocol.json")["model"]
    jobs, banks, candidates, ref = inputs(root)
    assert (
        jobs == read(d / "queries.json")
        and candidates == read(d / "candidates.json")
        and ref == read(d / "reference.json")
    )
    assert all(p.resolve() == (d / "banks" / k).resolve() for k, p in banks.items())

    src = ROOT / read(baseline / "design.json")["source"]
    eq = ROOT / read(src / "design.json")["eq"]
    gold = {r["uid"]: r["gold"] for r in read(eq / "7b_report.json")["rows"]}
    hh = ROOT / read(ROOT / cfg["source"] / "design.json")["source"]
    _, _, rs = sources(hh)
    _, _, spec, _ = source(rs)
    labels = {r["uid"]: r["interval"] for r in read(ROOT / spec["labels"])["rows"]}
    loc = {}
    for r in read(ROOT / cfg["source"] / "report.json")["rows"]:
        u = r["uid"]
        c = candidates[u]
        lo, hi = labels[u]
        views = jobs["wide_" + c["key"]][u]["views"]
        loc[u] = {
            a: int(any(lo <= t < hi for t in views[b])) for a, b in c["aliases"].items()
        }
        assert all(
            loc[u][a] == r["hits"][b] for a, b in zip("WHVS", ["W", "H", "VU", "SU"])
        )
    keys = []
    vals = {a: [] for a in ARMS}
    credit = {a: [] for a in ARMS}
    for u, c in candidates.items():
        keys.append(c["key"])
        k = "wide_" + c["key"]
        views = {}
        if u in jobs.get(k, {}):
            views = read(d / "shards/s0" / (u + ".json"))
            assert {a: v["presentation"] for a, v in views.items()} == jobs[k][u][
                "views"
            ]
        assert len({v["tokens"] for v in views.values()}) == 1
        for a, b in c["aliases"].items():
            v = views[b]
            vals[a].append(per_question(v, gold[u], None)[0])
            logits = v["original"]
            best = max(logits)
            credit[a].append(
                (24 // logits.count(best)) if logits[gold[u]] == best else 0
            )
    y = {a: np.stack(v) for a, v in vals.items()}
    z = {a: np.array(v) for a, v in credit.items()}
    assert all(np.array_equal(z[a], y[a][:, :24].sum(1)) for a in ARMS)
    totals = {a: float(v.sum() / 24) for a, v in z.items()}

    tests = {}
    transitions = {}
    for a, b in ["VW", "SW", "SX", "WH", "VH", "VS"]:
        t = stat(keys, y[a] - y[b])
        verify(keys, z[a] - z[b], 24, t["mean_rule"])
        tests[a + b] = t
        groups = {}
        for i, (u, c) in enumerate(candidates.items()):
            if c["aliases"][a] == c["aliases"][b]:
                continue
            tag = str(loc[u][a]) + str(loc[u][b]) if u in loc else "untimed"
            g = groups.setdefault(tag, dict(n=0, net24=0))
            g["n"] += 1
            g["net24"] += int(z[a][i] - z[b][i])
        assert sum(g["net24"] for g in groups.values()) == int((z[a] - z[b]).sum())
        transitions[a + b] = groups
    win = (
        lambda k: tests[k]["mean_rule"]["ci"][0] > 0
        and tests[k]["mean_rule"]["p"] < 0.05
    )
    write(
        root / "report.json",
        dict(
            design=DESIGN,
            at=reader.now(),
            complete=True,
            n=len(keys),
            totals=totals,
            tests=tests,
            transitions=transitions,
            passed=win("VW"),
            state_passed=win("SW") and win("SX"),
        ),
    )
    print(totals, win("VW"))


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
