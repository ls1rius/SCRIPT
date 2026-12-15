"""Query-blind extraction on compressed K images. Only the CPU report sees questions."""

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_mid_ties import inference
from script.run_frame_relevance import sources
from script.run_key8 import freeze, read, reader, write
from script_core.slot_notes import Key8, pack, parse, region, restore, select, unpack

DESIGN = "06f060f401606f2745f1ec48527084b49017d2ba244c844d5e87f9309b3e22a7"
PROMPT = (
    "Describe only what can be seen in this single image. Return exactly one line with "
    "four short fields separated by the character | in this order: setting | main visible subjects or objects | "
    "visible action or state | clearly readable words. Use at most six words per field. "
    "Write NONE for missing fields. No labels or explanation. Do not infer identities or unseen events."
)
LEASE = 21504
BATCH = 8


def prepare(root):
    d = root / "7b"
    src = ROOT / read(root / "design.json")["source"]
    _, paths = sources(src)
    keys = sorted(
        paths, key=lambda k: hashlib.sha256(("slot-v1/" + k).encode()).digest()
    )[:12]
    (d / "banks").mkdir(parents=True)
    for k in keys:
        (d / "banks" / k).symlink_to(paths[k])
    write(
        d / "protocol.json",
        {
            "keys": keys,
            "model": str(reader.MODEL_7B),
            "lease": LEASE,
            "prompt": PROMPT,
            "batch": BATCH,
        },
    )
    freeze(d, design=DESIGN)


def generate(r, images):
    content = [{"type": "image"}, {"type": "text", "text": PROMPT}]
    msg = r.processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    enc = r.processor(
        text=[msg] * len(images), images=images, padding=True, return_tensors="pt"
    ).to(r.model.device)
    assert (enc.input_ids == r.pad).sum().item() == 84 * len(images)
    with r.torch.inference_mode():
        gen = r.model.generate(**enc, do_sample=False, max_new_tokens=64)
    output = r.processor.batch_decode(
        gen[:, enc.input_ids.shape[1] :], skip_special_tokens=True
    )
    return [parse(x) for x in output]


def work(d):
    assert ROOT == d / "runtime" and os.environ["CUDA_VISIBLE_DEVICES"].startswith(
        "GPU-"
    )
    reader.clean.verify(d)
    cfg = read(d / "protocol.json")
    reader.MODEL = reader.MODEL_7B
    reader.PER_GPU = "18GiB"
    reader.GPU_COUNT = 1
    assert (
        cfg["model"] == str(reader.MODEL)
        and cfg["prompt"] == PROMPT
        and cfg["batch"] == BATCH
    )
    f = d / "shards/s0"
    f.mkdir(parents=True)
    r = reader.Reader32()
    r.processor.tokenizer.padding_side = "left"
    count = 0
    start = time.monotonic()
    for key in cfg["keys"]:
        raw = (d / "banks" / key).read_bytes()
        bank = Key8.restore(raw)
        data = bytearray(raw)
        stats = {
            "malformed": 0,
            "truncated": 0,
            "blank": 0,
            "used_bytes": 0,
            "too_small": 0,
        }
        for j in range(0, 192, BATCH):
            images = [bank.image(i) for i in range(j, j + BATCH)]
            notes = generate(r, images)
            if count == 0:
                if notes != generate(r, images) or not any(v and any(v) for v in notes):
                    raise ValueError("first batch empty or non-repeatable")
                write(
                    f / "gate.json",
                    {"repeat": True, "parsed": sum(x is not None for x in notes)},
                )
            assert len(notes) == BATCH
            for i, note in enumerate(notes, j):
                s = region(data, i)
                space = s.stop - s.start
                stats["malformed"] += int(note is None)
                stats["too_small"] += int(space < 4)
                fields = note or [""] * 4
                data[s] = pack(fields, space)
                actual = unpack(data[s])
                stats["blank"] += int(not any(actual))
                stats["truncated"] += int(actual != fields)
                stats["used_bytes"] += min(space, 4) + sum(
                    len(t.encode()) for t in actual
                )
            count += len(notes)
            write(
                f / "progress.json",
                {
                    "at": reader.now(),
                    "completed": count,
                    "planned": len(cfg["keys"]) * 192,
                    "seconds": time.monotonic() - start,
                    "peak_mib": r.torch.cuda.max_memory_allocated() // 2**20,
                },
            )
        assert restore(data)[0].storage == raw and len(data) == len(raw) <= 2**20
        path = f / (key + ".bin")
        with path.open("xb") as handle:
            handle.write(data)
        write(f / (key + ".json"), dict(stats, sha=reader.sha(path), size=len(data)))
        print(key, stats, flush=True)


def report(root):
    d = root / "7b"
    reader.clean.verify(d)
    f = d / "shards/s0"
    assert read(d / "control/queue_status.json")["state"] == "complete"
    assert (
        read(f / "gate.json")["repeat"]
        and read(f / "progress.json")["completed"] == 2304
    )
    src = ROOT / read(root / "design.json")["source"]
    jobs, paths = sources(src)
    cfg = read(src / "design.json")
    parent = ROOT / cfg["source"]
    old = read(parent / "7b/routes.json")
    idx = ROOT / read(parent / "design.json")["index"] / "gpu/shards/s0"
    selections = {}
    stats = {}
    for k in read(d / "protocol.json")["keys"]:
        path = f / (k + ".bin")
        stats[k] = read(f / (k + ".json"))
        assert reader.sha(path) == stats[k]["sha"]
        bank, notes = restore(path.read_bytes())
        assert bank.storage == paths[k].read_bytes() and len(bank.storage) == 1048516
        z = read(idx / (k + ".json"))
        assert z["times"] == bank.times()
        for u, q in jobs[k].items():
            scores = z["key8"][z["uids"].index(u)]
            ids = select(q, scores, notes)
            assert all(len(set(v)) == 16 for v in ids.values())
            pics = {m: sorted(z["times"][j] for j in v) for m, v in ids.items()}
            assert pics["K"] == old[u]["routed"]["K"]
            selections[u] = {"key": k, "choices": pics}
    assert len(selections) == 158
    write(root / "selections.json", selections)
    ann = ROOT / cfg["labels"]
    assert reader.sha(ann) == cfg["labels_sha"]
    spans = {r["uid"]: r["interval"] for r in read(ann)["rows"]}
    rows = []
    times = {k: read(idx / (k + ".json"))["times"] for k in stats}
    for u, row in selections.items():
        if not spans[u]:
            continue
        lo, hi = spans[u]
        arms = dict(row["choices"], available=times[row["key"]])
        hits = {m: int(any(lo <= t < hi for t in seq)) for m, seq in arms.items()}
        rows.append({"uid": u, "key": row["key"], "hits": hits})
    keys = np.array([r["key"] for r in rows])
    hits = {m: np.array([r["hits"][m] for r in rows]) for m in rows[0]["hits"]}
    tests = {}
    for a, b in [("hybrid", "K"), ("hybrid", "shift"), ("no_text", "K")]:
        diff = hits[a] - hits[b]
        tests[a + "-" + b] = dict(
            inference(keys, diff), gains=int(sum(diff > 0)), losses=int(sum(diff < 0))
        )
    write(
        root / "report.json",
        {
            "complete": True,
            "at": reader.now(),
            "design": DESIGN,
            "localization_only": True,
            "n": len(rows),
            "totals": {k: int(v.sum()) for k, v in hits.items()},
            "tests": tests,
            "storage": stats,
            "rows": rows,
            "progress": read(f / "progress.json"),
        },
    )
    print(tests)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    d = a.out.resolve()
    assert reader.sha(d / "design.json") == DESIGN
    if a.cmd == "supervise":
        assert a.gpu
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = LEASE
        reader.ROOT = d / "runtime"
        reader.ENTRY = "script/run_slot_notes.py"
        reader.supervise(d, list(a.gpu))
    else:
        {"prepare": prepare, "work": work, "report": report}[a.cmd](d)
