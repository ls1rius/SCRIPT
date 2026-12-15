"""Read only surviving, separately decoded miniatures under two timestamp masks."""

from pathlib import Path
import argparse, sys, io
from PIL import Image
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
from script.report_lv_mini import select, inputs as mini_inputs
from script_core.lv_mini import (
    SIZE,
    LOG,
    META,
    STRIDE,
    COUNT,
    ROOM,
    HEADER,
    SHAPE,
    Mini,
)

DESIGN = "0e60df2e4893562d3b76515a22e8ced87cd8c31a6860173f4da829a1c1957077"
ENTRY = "script/run_lv_mini_qa.py"
ARMS = "DF"


def packets(path):
    if path.name.startswith("index_"):
        return archive(path)
    assert path.stat().st_size == SIZE
    times, entries = [], []
    with path.open("rb") as f:
        for j in range(COUNT):
            off = LOG + META.size + j * STRIDE + 4
            f.seek(off)
            ms, n = HEADER.unpack(f.read(8))
            assert 0 < n <= ROOM - 8
            times.append(ms / 1000)
            entries.append((path, off + 8, n))
    return COUNT, times, entries


def frame(ref):
    if not isinstance(ref, tuple):
        return ref
    path, off, n = ref
    with path.open("rb") as f:
        f.seek(off)
        buf = f.read(n)
    with Image.open(io.BytesIO(buf)) as im:
        assert im.size == SHAPE
        return im.convert("RGB").resize((336, 196), Image.Resampling.BILINEAR)


def inputs(root):
    cfg = read(root / "design.json")
    mini = ROOT / cfg["mini"]
    assert reader.sha(mini / "report.json") == cfg["mini_sha"]
    _, dense, _ = mini_inputs(mini)
    live = read(dense / "design.json")
    base = ROOT / live["source"]
    assert reader.sha(base / "routes.json") == live["routes_sha"]
    routes = read(base / "routes.json")
    prior = ROOT / cfg["source"]
    assert reader.sha(prior / "design.json") == PRIOR
    origin = read(prior / "7b/routes.json")
    full = ROOT / cfg["full"] / "7b"
    assert reader.sha(full / "design.json") == cfg["full_design"]
    old = read(full / "queries.json")
    owners = read(full / "candidates.json")
    gate = ROOT / cfg["gate"] / "7b"
    assert reader.sha(gate / "design.json") == cfg["gate_design"]
    ref = read(gate / "reference.json")
    first = read(gate / "queries.json")
    name = next(iter(first))
    jobs = {name: {"anchor": first[name]["anchor"]}}
    banks = {name: gate / "banks" / name}
    candidates = {}
    expected = {r["uid"]: r for r in read(mini / "report.json")["rows"]}
    for k, v in read(mini / "metrics.json").items():
        name = "mini_" + k
        path = mini / "states" / k
        assert reader.sha(path) == v["sha"]
        banks[name] = path
        data = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(data) == routes[k]["inputs"]
        with np.load(data) as z:
            ids, text = z["uids"].tolist(), z["text"]
        ts, _, choices = select(Mini.restore(path.read_bytes()), text)
        _, times, entries = packets(path)
        assert sorted(times) == ts.tolist()
        assert frame(entries[0]).size == (336, 196)
        for i, u in enumerate(ids):
            c = origin[u]
            if c["clock"]:
                continue
            assert c["key"] == k and u not in candidates
            views = {a: sorted(choices[a][i].tolist()) for a in ARMS}
            old_job = old["journal_" + k][u]
            assert (
                old_job["prompt"] == c["prompt"]
                and views["F"] == old_job["views"][owners[u]["aliases"]["U"]]
            )
            if u in expected:
                assert all(views[a] == sorted(expected[u]["times"][a]) for a in ARMS)
            aliases = {a: a for a in ARMS}
            if views["D"] == views["F"]:
                aliases["F"] = "D"
                del views["F"]
            candidates[u] = dict(key=k, aliases=aliases)
            jobs.setdefault(name, {})[u] = dict(prompt=c["prompt"], views=views)
    assert len(candidates) == 1096 and set(expected) <= set(candidates)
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
        assert {a: v["presentation"] for a, v in views.items()} == jobs["mini_" + k][
            uid
        ]["views"]
        assert len({v["tokens"] for v in views.values()}) == 1
        for a, owner in c["aliases"].items():
            vals[a].append(per_question(views[owner], gold[uid], None)[0])
    y = {a: np.stack(v) for a, v in vals.items()}
    tests = {a: stat(keys, y["D"] - y[a]) for a in "F"}
    totals = {a: float(v[:, :24].sum() / 24) for a, v in y.items()}
    passed = all(
        tests[a]["mean_rule"]["ci"][0] > 0 and tests[a]["mean_rule"]["p"] < 0.05
        for a in "F"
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
            within_mini_passed=passed,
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
