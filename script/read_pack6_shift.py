"""Read only new compact frame lists. Reuse scores on exactly identical inputs."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_key8 import gather
from script.report_reference_mask import contrast
from script.run_pack6_shift import DESIGN, PackedStream, freeze, read, reader, write
from script_core.sealed_index import HEADER, decode

ENTRY = "script/read_pack6_shift.py"


def plan(old, a, b):
    new = {}
    from_arm = {}
    for arm, times in [("A", a), ("B", b)]:
        if len(times) != 16 or times != sorted(set(times)):
            raise ValueError("invalid selection")
        if times == old:
            from_arm[arm] = "key8"
        elif times == new.get("A"):
            from_arm[arm] = "A"
        else:
            new[arm] = times
            from_arm[arm] = arm
    return new, from_arm


def build(src, old):
    folder = src / "shards/s0"
    tasks = {}
    routes = {}
    gate = None
    for k, items in read(old / "queries.json").items():
        result = read(folder / (k + ".json"))
        assert (
            reader.sha(folder / (k + ".packed")) == result["sha"]
            and list(items) == result["uids"]
        )
        for i, (uid, q) in enumerate(items.items()):
            cached = read(old / "shards/s0" / (uid + ".json"))["key8"]
            assert cached["times"] == q["selections"]["key8"]
            choices = result["choices"]
            new, which = plan(cached["times"], choices["A"][i], choices["B"][i])
            routes[uid] = which
            if not new:
                continue
            tasks.setdefault(k, {})[uid] = {"prompt": q["prompt"], "selections": new}
            if gate is None:
                gate = {
                    "key": k,
                    "uid": uid,
                    "times": cached["times"],
                    "raw": cached["raw"],
                }
    assert gate is not None
    return tasks, routes, gate


def prepare(root):
    src = root / "gpu"
    reader.clean.verify(src)
    assert (
        read(src / "report.json")["complete"]
        and reader.sha(src / "design.json") == DESIGN
    )
    base = Path(read(src / "protocol.json")["source"])
    assert gather(base)[0] == read(base / "report.json")["rows"]
    for j in range(3):
        out = root / f"part-{j}"
        old = base / out.name
        tasks, _, gate = build(src, old)
        out.mkdir()
        (out / "data").mkdir()
        for k in tasks:
            (out / "data" / k).symlink_to(src / "shards/s0" / (k + ".packed"))
        write(out / "cases.json", tasks)
        write(out / "gate.json", gate)
        write(
            out / "protocol.json",
            {
                "at": reader.now(),
                "old": str(old),
                "model": str(reader.MODEL_7B),
                "questions": sum(map(len, tasks.values())),
            },
        )
        freeze(out, design=DESIGN)


def work(out):
    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise ValueError("use supervisor")
    reader.clean.verify(out)
    folder = out / "shards/s0"
    folder.mkdir(parents=True)
    p = read(out / "protocol.json")
    reader.MODEL = Path(p["model"])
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
    done = calls = 0
    for k, qs in read(out / "cases.json").items():
        state = PackedStream.restore((out / "data" / k).read_bytes())
        images = {}
        for v in state.entries.values():
            t, n = HEADER.unpack_from(v)
            images[t / 1000] = decode(v[8 : 8 + n])
        for uid, q in qs.items():

            def score(times, q=q, images=images):
                final = {
                    "head": "Answer the multiple-choice question using the video frames. Respond with just the letter of the correct option.",
                    "prompts": [q["prompt"]],
                }
                result = model.letters_of(
                    final,
                    [{"time": f"{t:.3f}"} for t in times],
                    [images[t] for t in times],
                )
                assert (
                    result["image_tokens"] == 1344
                    and len(result["raw"]) == 4
                    and np.isfinite(result["raw"]).all()
                )
                return dict(result, times=times)

            if not done:
                gate = read(out / "gate.json")
                assert (k, uid) == (gate["key"], gate["uid"])
                z = score(gate["times"])["raw"]
                delta = float(np.max(np.abs(np.subtract(z, gate["raw"]))))
                assert delta <= 0.05 and np.argmax(z) == np.argmax(gate["raw"])
                write(folder / "gate.json", {"delta": delta})
            rows = {a: score(t) for a, t in q["selections"].items()}
            write(folder / (uid + ".json"), rows)
            done += 1
            calls += len(rows)
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "completed": done,
                    "planned": p["questions"],
                    "calls": calls,
                    "peak_mib": model.torch.cuda.max_memory_allocated() // 2**20,
                },
            )
    assert done == p["questions"]


def report(root):
    src = root / "gpu"
    reader.clean.verify(src)
    assert (
        read(src / "report.json")["complete"]
        and reader.sha(src / "design.json") == DESIGN
    )
    base = Path(read(src / "protocol.json")["source"])
    rows, _ = gather(base)
    assert rows == read(base / "report.json")["rows"]
    index = {r["uid"]: r for r in rows}
    calls = 0
    for j in range(3):
        out = root / f"part-{j}"
        old = base / out.name
        reader.clean.verify(out)
        tasks, routes, gate = build(src, old)
        assert tasks == read(out / "cases.json") and gate == read(out / "gate.json")
        assert all(
            (out / "data" / k).samefile(src / "shards/s0" / (k + ".packed"))
            for k in tasks
        )
        folder = out / "shards/s0"
        assert read(folder / "gate.json")["delta"] <= 0.05
        labels = read(Path(read(old / "protocol.json")["old"]) / "evaluation.json")
        for uid, which in routes.items():
            r = index[uid]
            k = r["key"]
            new = tasks.get(k, {}).get(uid, {}).get("selections", {})
            fresh = read(folder / (uid + ".json")) if new else {}
            assert set(fresh) == set(new)
            calls += len(fresh)
            for a, z in fresh.items():
                assert (
                    z["times"] == new[a]
                    and len(z["raw"]) == 4
                    and np.isfinite(z["raw"]).all()
                    and z["image_tokens"] == 1344
                )
            for a, s in which.items():
                pred = (
                    r["pred"]["key8"]
                    if s == "key8"
                    else "ABCD"[np.argmax(fresh[s]["raw"])]
                )
                r["pred"][a] = pred
                r["ok"][a] = pred == labels[uid]["answer"]
            r["from"] = which
            del r["hit"], r["shared"]
    counts = {a: sum(r["ok"][a] for r in rows) for a in rows[0]["ok"]}
    pairs = {}
    for b in ("key8", "scan5461", "B"):
        c = contrast(rows, {"A": 1, b: -1})
        c["changed"] = sum(r["pred"]["A"] != r["pred"][b] for r in rows)
        if b == "key8":
            c.update(threshold_pp=-2, supported=bool(c["ci_pp"][0] > -2))
        pairs[b] = c
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "new_calls": calls,
            "correct": counts,
            "comparisons": pairs,
            "rows": rows,
        },
    )
    print(calls, counts, pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root)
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
