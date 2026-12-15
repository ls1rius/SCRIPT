"""Score the same unknown question at two causal prefixes and a surviving-slot control."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_order_scores import evidence
from script.report_reference_mask import contrast
from script.run_prefix_delay import ARMS, freeze, inputs, read, reader, write
from script_core.delay_protocol import REPLICA, profile
from script_core.order_cross import video_interval
from script_core.packet_key8 import Key8
from script_core.sealed_index import decode

ENTRY = "script/read_prefix_delay.py"


def partitions(cases):
    buckets = [[] for _ in range(3)]
    sizes = [0] * 3
    for k in sorted(cases, key=lambda k: (-len(cases[k]["early"]), k)):
        j = sizes.index(min(sizes))
        sizes[j] += len(cases[k]["early"])
        buckets[j].append(k)
    return buckets


def build(src):
    reader.clean.verify(src)
    assert profile(src) == profile(src.parent)
    meta = read(src / "protocol.json")
    base = Path(meta["base"])
    assert read(base / "summary.json")["exact"]
    source = Path(meta["source"])
    cases, gold, _ = inputs(base, source)
    assert cases == read(src / "cases.json")
    report = read(src / "report.json")
    assert report["complete"] and not report["endpoint_changes"]
    archive = Path(read(source / "protocol.json")["key8"])
    prompts = {}
    scores = {}
    for p in sorted(archive.glob("part-*")):
        for k, qs in read(p / "queries.json").items():
            if k in cases:
                prompts[k] = qs
                scores[k] = p / "shards/s0"
    tasks = {}
    gates = {}
    for k, v in cases.items():
        rec = read(src / "shards/s0" / (k + ".json"))
        assert rec["hashes"] == {
            p.name: reader.sha(p) for p in (src / "shards/s0" / k).iterdir()
        }
        tasks[k] = {}
        for u in v["early"]:
            assert v["stems"][u] == prompts[k][u]["query"]
            z = rec["cases"][u]
            chosen = {a: z[a]["chosen"] for a in ARMS}
            tasks[k][u] = {"prompt": prompts[k][u]["prompt"], "selections": chosen}
            if k not in gates:
                orig = read(scores[k] / (u + ".json"))["key8"]
                gates[k] = {
                    "uid": u,
                    "key": k,
                    "times": orig["times"],
                    "raw": orig["raw"],
                }
    return partitions(cases), tasks, gates, gold, source


def prepare(root):
    src = root / "gpu"
    parts, tasks, gates, _, source = build(src)
    for j, keys in enumerate(parts):
        out = root / f"part-{j}"
        out.mkdir()
        (out / "data").mkdir()
        for k in keys:
            (out / "data" / k).mkdir()
            for f in (src / "shards/s0" / k).iterdir():
                (out / "data" / k / f.name).symlink_to(f)
        (out / "gate.key8").symlink_to(source / "data" / (keys[0] + ".key8"))
        write(out / "gate.json", gates[keys[0]])
        write(out / "cases.json", {k: tasks[k] for k in keys})
        write(
            out / "protocol.json",
            {
                "at": reader.now(),
                "model": str(reader.MODEL_7B),
                "questions": sum(len(tasks[k]) for k in keys),
            },
        )
        freeze(out, design=profile(root).delay)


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

    untimed = set(p.get("untimed_arms", []))

    def score(prompt, times, images, hide_times=False):
        final = {
            "untimed_frames": hide_times,
            "head": "Answer the multiple-choice question using the video frames. Respond with just the letter of the correct option.",
            "prompts": [prompt],
        }
        z = model.letters_of(final, [{"time": f"{t:.3f}"} for t in times], images)
        assert (
            z["image_tokens"] == 1344
            and len(z["raw"]) == 4
            and np.isfinite(z["raw"]).all()
        )
        return dict(z, times=times)

    gate = read(out / "gate.json")
    allcases = read(out / "cases.json")
    y = Key8.restore((out / "gate.key8").read_bytes())
    rgb = [y.image(y.times().index(t)) for t in gate["times"]]
    z = score(allcases[gate["key"]][gate["uid"]]["prompt"], gate["times"], rgb)["raw"]
    delta = float(np.max(np.abs(np.subtract(z, gate["raw"]))))
    assert delta <= 0.05 and np.argmax(z) == np.argmax(gate["raw"])
    write(folder / "gate.json", {"delta": delta})
    del y, rgb
    for k, qs in allcases.items():
        for u, q in qs.items():
            results = {}
            reused = {}
            for a, times in q["selections"].items():
                hide_times = a in untimed
                key = hide_times, tuple(times)
                if key not in reused:
                    frames = [
                        decode(
                            (
                                out / "data" / k / (str(round(t * 1000)) + ".jpg")
                            ).read_bytes()
                        )
                        for t in times
                    ]
                    reused[key] = score(q["prompt"], times, frames, hide_times)
                    if untimed:
                        reused[key]["untimed"] = hide_times
                    calls += 1
                results[a] = reused[key]
            write(folder / (u + ".json"), results)
            done += 1
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "planned": p["questions"],
                    "completed": done,
                    "calls": calls,
                    "peak_mib": model.torch.cuda.max_memory_allocated() // 2**20,
                },
            )
    assert done == p["questions"]


def planned(rows):
    outcomes = {"qa": contrast(rows, {"L600": 1, "E30": -1}, True)}
    hits = [
        {"key": r["key"], "ok": {a: z[1] for a, z in r["hits"].items()}} for r in rows
    ]
    outcomes["hit"] = contrast(hits, {"L600": 1, "S600": -1}, True)
    for result in outcomes.values():
        result["drop_supported"] = result["ci_pp"][1] < 0
    return outcomes


def report(root):
    src = root / "gpu"
    parts, tasks, gates, gold, _ = build(src)
    hits = read(src / "report.json")["rows"]
    rows = []
    calls = 0
    for j, keys in enumerate(parts):
        out = root / f"part-{j}"
        reader.clean.verify(out)
        assert (
            read(out / "cases.json") == {k: tasks[k] for k in keys}
            and read(out / "gate.json") == gates[keys[0]]
        )
        folder = out / "shards/s0"
        assert read(folder / "gate.json")["delta"] <= 0.05
        calls += read(folder / "progress.json")["calls"]
        for k in keys:
            for u, q in tasks[k].items():
                z = read(folder / (u + ".json"))
                r = {
                    "key": k,
                    "uid": u,
                    "scores": {},
                    "ok": {},
                    "selected": q["selections"],
                    "hits": hits[u],
                }
                for a in ARMS:
                    assert (
                        z[a]["times"] == q["selections"][a]
                        and z[a]["image_tokens"] == 1344
                    )
                    r["scores"][a] = evidence(z[a]["raw"], gold[u]["answer"])
                    r["ok"][a] = r["scores"][a]["accuracy"]
                rows.append(r)
    assert (
        len(rows) == len({r["uid"] for r in rows}) == profile(root).eligible
        and len({r["key"] for r in rows}) == profile(root).videos
    )
    metrics = {}
    for a, b in [("L600", "E30"), ("S600", "E30"), ("L600", "S600")]:
        c = contrast(rows, {a: 1, b: -1})
        c["shared"] = float(
            np.mean([len(set(r["selected"][a]) & set(r["selected"][b])) for r in rows])
        )
        c["changed"] = sum(
            r["scores"][a]["pred"] != r["scores"][b]["pred"] for r in rows
        )
        for field in ("credit", "logp", "hit", "stored"):
            if field in ("hit", "stored"):
                i = int(field == "hit")
                vals = [int(r["hits"][a][i]) - int(r["hits"][b][i]) for r in rows]
            else:
                vals = [r["scores"][a][field] - r["scores"][b][field] for r in rows]
            interval = video_interval([r["key"] for r in rows], vals)
            del interval["per_video_sum"]
            c[field] = interval
        metrics[a + "_vs_" + b] = c
    assert (
        metrics["L600_vs_E30"]["net"]
        == metrics["S600_vs_E30"]["net"] + metrics["L600_vs_S600"]["net"]
    )
    correct = {a: sum(r["ok"][a] for r in rows) for a in ARMS}
    write(
        root / "report.json",
        {
            "complete": True,
            "at": reader.now(),
            "calls": calls,
            "correct": correct,
            "pairs": metrics,
            "rows": rows,
        },
    )
    print(calls, correct, metrics)
    if profile(root) == REPLICA:
        results = planned(rows)
        write(root / "planned.json", results)
        print(results)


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
