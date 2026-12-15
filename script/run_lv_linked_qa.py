"""LVBench QA on sealed version-linked image evidence, reading 16 JPEGs per view."""

from pathlib import Path
import argparse, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_evicted_qa import (
    reader,
    freeze,
    read,
    write,
    work,
    LEASE,
    PRIOR,
    archive,
)
from script.run_lv_linked import source, load, rank, paths
from script_core.lv_journal import COUNT, HEADER, ROOM, SIZE, IMAGES
from script_core.lv_edge import slot, META
from script_core.sealed_index import decode

DESIGN = "c604be110c3d41443bad2c00b7534facb25d6683fe2cd2a085e467851eda4f20"
ENTRY = "script/run_lv_linked_qa.py"
ARMS = "LMXU"


def packets(path):
    if path.name.startswith("index_"):
        return archive(path)
    assert path.stat().st_size == SIZE
    stamps = []
    entries = []
    with path.open("rb") as f:
        for j in range(COUNT):
            offset = SIZE - IMAGES + slot(j) + META.size
            f.seek(offset)
            ms, n = HEADER.unpack(f.read(HEADER.size))
            assert 0 < n <= ROOM - HEADER.size
            stamps.append(ms / 1000)
            entries.append((path, offset + HEADER.size, n))
    return COUNT, stamps, entries


def frame(ref):
    if not isinstance(ref, tuple):
        return ref
    path, offset, n = ref
    with path.open("rb") as f:
        f.seek(offset)
        buf = f.read(n)
        assert len(buf) == n
        return decode(buf)


def unique_views(choices, times):
    views, aliases = {}, {}
    for a in ARMS:
        seq = sorted((times[choices[a][0]] / 1000).tolist())
        assert len(set(seq)) == 16
        owner = next((k for k, x in views.items() if x == seq), a)
        aliases[a] = owner
        views[owner] = seq
    return views, aliases


def inputs(root):
    cfg = read(root / "design.json")
    linked = ROOT / cfg["linked"]
    assert reader.sha(linked / "design.json") == cfg["linked_design"]
    src = source(linked)
    live = read(paths(src) / "design.json")
    base = ROOT / live["source"]
    assert reader.sha(base / "routes.json") == live["routes_sha"]
    routes = read(base / "routes.json")
    prior = ROOT / cfg["source"]
    assert reader.sha(prior / "design.json") == PRIOR
    origin = read(prior / "7b/routes.json")
    gate = ROOT / cfg["gate"] / "7b"
    assert reader.sha(gate / "design.json") == cfg["gate_design"]
    gate_jobs = read(gate / "queries.json")
    gate_key = next(iter(gate_jobs))
    ref = read(gate / "reference.json")
    jobs = {gate_key: {"anchor": gate_jobs[gate_key]["anchor"]}}
    banks = {gate_key: gate / "banks" / gate_key}
    candidates = {}
    check = read(linked / "report.json")
    assert check["complete"] and check["design"] == cfg["linked_design"]
    expected = {r["uid"]: r for r in check["rows"]}
    seen = set()
    for k in read(src / "metrics.json"):
        state = load(src, k)
        f = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(f) == routes[k]["inputs"]
        with np.load(f) as z:
            text, uids = z["text"], z["uids"].tolist()
        choices, times, _ = rank(state, text)
        name = "journal_" + k
        banks[name] = src / "states" / k
        assert sorted(packets(banks[name])[1]) == (times / 1000).tolist()
        for uid, row in zip(uids, choices, strict=True):
            c = origin[uid]
            assert c["key"] == k
            if c["clock"]:
                continue
            assert uid not in candidates
            if uid in expected:
                assert expected[uid]["key"] == k
                assert all(row[a][0].tolist() == expected[uid]["ids"][a] for a in ARMS)
                seen.add(uid)
            views, aliases = unique_views(row, times)
            jobs.setdefault(name, {})[uid] = dict(prompt=c["prompt"], views=views)
            candidates[uid] = dict(key=k, aliases=aliases)
    assert len(seen) == len(expected) == 1089 and len(candidates) == 1096
    return jobs, banks, candidates, ref


def report(root):
    from script.report_lv_coupling import per_question, stat

    d = root / "7b"
    reader.clean.verify(d)
    out = d / "shards/s0"
    assert read(d / "control/queue_status.json")["state"] == "complete"
    assert (
        read(out / "progress.json")["completed"] == 1097
        and read(out / "gate.json")["delta"] <= 0.05
    )
    jobs, banks, candidates, ref = inputs(root)
    assert (
        jobs == read(d / "queries.json")
        and candidates == read(d / "candidates.json")
        and ref == read(d / "reference.json")
    )
    assert all(p.resolve() == (d / "banks" / k).resolve() for k, p in banks.items())
    src = ROOT / read(root / "design.json")["source"]
    eq = ROOT / read(src / "design.json")["eq"]
    gold = {r["uid"]: r["gold"] for r in read(eq / "7b_report.json")["rows"]}
    vals = {a: [] for a in ARMS}
    keys = []
    for uid, c in candidates.items():
        k = c["key"]
        keys.append(k)
        views = read(out / (uid + ".json"))
        assert {a: v["presentation"] for a, v in views.items()} == jobs["journal_" + k][
            uid
        ]["views"]
        assert len({v["tokens"] for v in views.values()}) == 1
        for a, owner in c["aliases"].items():
            vals[a].append(per_question(views[owner], gold[uid], None)[0])
    y = {a: np.stack(v) for a, v in vals.items()}
    tests = {a: stat(keys, y["L"] - y[a]) for a in "MXU"}
    totals = {a: float(v[:, :24].sum() / 24) for a, v in y.items()}
    passed = all(
        tests[a]["mean_rule"]["ci"][0] > 0 and tests[a]["mean_rule"]["p"] < 0.05
        for a in "UX"
    )
    write(
        root / "report.json",
        dict(
            at=reader.now(),
            design=DESIGN,
            complete=True,
            n=len(keys),
            tests=tests,
            totals=totals,
            passed=passed,
        ),
    )
    print(totals, passed)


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
            "questions": 1097,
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
