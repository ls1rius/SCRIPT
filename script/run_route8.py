"""Matched explicit timestamp readout across two byte-limited caches."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_key8 import gather, read, reader, write
from script.report_reference_mask import contrast
from script.run_key8 import Key8, freeze
from script_core.clock_query import nearest, target
from script_core.equal_bytes import load_small

ENTRY = "script/run_route8.py"
DESIGN = "602fb20096ca5b4f307cddaef0f4f81042c673bb166d8fed15cf390ea4097e98"
ARMS = ("route8", "route5461")


def build(src, clock):
    rows, _ = gather(src)
    assert rows == read(src / "report.json")["rows"]
    prior = {r["uid"]: r for r in read(clock / "route.json")["rows"]}
    timed = {}
    for d in sorted((clock / "test").glob("part-*")):
        reader.clean.verify(d)
        for k, qs in read(d / "cases.json").items():
            for u, q in qs.items():
                assert u not in timed
                timed[u] = (k, q["prompt"], q["selections"]["clock192"])
    cases = {}
    banks = {}
    gate = None
    labels = {}
    for j in range(3):
        part = src / f"part-{j}"
        old = Path(read(part / "protocol.json")["old"])
        labels.update(read(old / "evaluation.json"))
        for k, qs in read(part / "queries.json").items():
            file = part / "banks" / k
            grid = Key8.restore(file.read_bytes()).times()
            for uid, q in qs.items():
                center = target(q["query"])
                assert (center is not None) == (uid in timed)
                assert prior[uid]["center"] == center
                if center is None:
                    continue
                times = nearest(grid, center)
                assert timed[uid] == (k, q["prompt"], times)
                cases.setdefault(k, {})[uid] = {"prompt": q["prompt"], "times": times}
                banks[k] = (file, old / "data" / (k + ".small"))
                if gate is None:
                    x = read(part / "shards/s0" / (uid + ".json"))["key8"]
                    gate = {"key": k, "uid": uid, "times": x["times"], "raw": x["raw"]}
    assert len(timed) == sum(map(len, cases.values())) == 178
    for r in rows:
        u = r["uid"]
        for cap in ("64", "192"):
            assert prior[u]["pred"]["k" + cap] == r["pred"]["k" + cap]
            r["ok"]["route" + cap] = (
                prior[u]["pred"]["hybrid" + cap] == labels[u]["answer"]
            )
    return cases, gate, banks, rows, labels


def prepare(out, src, clock):
    cases, gate, banks, _, _ = build(src, clock)
    out.mkdir()
    (out / "data").mkdir()
    for k, (file, small) in banks.items():
        (out / "data" / k).symlink_to(file)
        (out / "data" / (k + ".small")).symlink_to(small)
    write(
        out / "protocol.json",
        {
            "at": reader.now(),
            "source": str(src),
            "clock": str(clock),
            "model": str(reader.MODEL_7B),
        },
    )
    write(out / "cases.json", cases)
    write(out / "gate.json", gate)
    freeze(out, design=DESIGN)


def work(out):
    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise ValueError("use supervisor")
    reader.clean.verify(out)
    folder = out / "shards/s0"
    folder.mkdir(parents=True)
    reader.MODEL = Path(read(out / "protocol.json")["model"])
    reader.GPU_COUNT = 1
    reader.PER_GPU = "18GiB"
    reader.fp.FRAME_NOTE = "These {n} frames are from a single video in chronological order. Times are in seconds. "
    model = reader.Reader32()
    tokens = [
        model.processor.tokenizer.encode(x, add_special_tokens=False) for x in "ABCD"
    ]
    assert tokens == [[32], [33], [34], [35]]
    model.prefix = []
    model.letters = [t[0] for t in tokens]
    done = 0
    for k, qs in read(out / "cases.json").items():
        bank = Key8.restore((out / "data" / k).read_bytes())
        n, grid, other = load_small(out / "data" / (k + ".small"))
        assert bank.n == n and bank.times() == grid
        for uid, q in qs.items():

            def score(times, arm, grid=grid, q=q, bank=bank, other=other):
                images = [
                    bank.image(grid.index(t))
                    if arm == ARMS[0]
                    else other[grid.index(t)]
                    for t in times
                ]
                final = {
                    "head": "Answer the multiple-choice question using the video frames. Respond with just the letter of the correct option.",
                    "prompts": [q["prompt"]],
                }
                y = model.letters_of(
                    final, [{"time": f"{t:.3f}"} for t in times], images
                )
                assert (
                    y["image_tokens"] == 1344
                    and len(y["raw"]) == 4
                    and np.isfinite(y["raw"]).all()
                )
                return dict(y, times=times)

            if not done:
                gate = read(out / "gate.json")
                assert (k, uid) == (gate["key"], gate["uid"])
                z = score(gate["times"], ARMS[0])["raw"]
                delta = float(np.max(np.abs(np.subtract(z, gate["raw"]))))
                assert delta <= 0.05 and np.argmax(z) == np.argmax(gate["raw"])
                write(folder / "gate.json", {"delta": delta})
            write(folder / (uid + ".json"), {a: score(q["times"], a) for a in ARMS})
            done += 1
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "completed": done,
                    "planned": 178,
                    "peak_mib": model.torch.cuda.max_memory_allocated() // 2**20,
                },
            )
    assert done == 178


def report(out):
    reader.clean.verify(out)
    assert reader.sha(out / "design.json") == DESIGN
    p = read(out / "protocol.json")
    cases, gate, banks, rows, labels = build(Path(p["source"]), Path(p["clock"]))
    assert cases == read(out / "cases.json") and gate == read(out / "gate.json")
    for k, (f, small) in banks.items():
        assert (out / "data" / k).samefile(f) and (
            out / "data" / (k + ".small")
        ).samefile(small)
    folder = out / "shards/s0"
    assert (
        read(folder / "gate.json")["delta"] <= 0.05
        and read(folder / "progress.json")["completed"] == 178
    )
    for r in rows:
        k, u = r["key"], r["uid"]
        r["clock"] = u in cases.get(k, {})
        if r["clock"]:
            y = read(folder / (u + ".json"))
            for a in ARMS:
                z = y[a]
                assert (
                    z["times"] == cases[k][u]["times"]
                    and z["image_tokens"] == 1344
                    and len(z["raw"]) == 4
                    and np.isfinite(z["raw"]).all()
                )
                r["ok"][a] = "ABCD"[np.argmax(z["raw"])] == labels[u]["answer"]
        else:
            for a, b in zip(ARMS, ("key8", "scan5461"), strict=True):
                r["ok"][a] = r["ok"][b]
        for field in ("pred", "shared", "hit"):
            r.pop(field)
    result = {}
    for subset, d in [
        ("all", rows),
        ("clock", [r for r in rows if r["clock"]]),
        ("other", [r for r in rows if not r["clock"]]),
    ]:
        totals = {a: sum(r["ok"][a] for r in d) for a in d[0]["ok"]}
        comps = {}
        for a, b in [
            ("route8", "key8"),
            ("route8", "route5461"),
            ("route5461", "scan5461"),
            ("route8", "route64"),
            ("route8", "route192"),
        ]:
            threshold = {
                ("clock", "route8", "key8"): 0,
                ("all", "route8", "route5461"): -3,
            }.get((subset, a, b))
            c = contrast(d, {a: 1, b: -1}, threshold is not None)
            if threshold is not None:
                c.update(
                    threshold_pp=threshold, supported=bool(c["ci_pp"][0] > threshold)
                )
            comps[a + "_vs_" + b] = c
        result[subset] = {"n": len(d), "correct": totals, "comparisons": comps}
    assert result["clock"]["n"] == 178
    write(out / "report.json", dict(result, at=reader.now(), complete=True, rows=rows))
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--clock", type=Path)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root, a.source.resolve(), a.clock.resolve())
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 21504
        reader.supervise(root, list(a.gpu))
    elif a.cmd == "work":
        work(root)
    else:
        report(root)
