"""Causal delayed LVBench reads, with a surviving-only intervention."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_key_factor import freeze, read, reader, top16, write
from script_core.delay_protocol import profile
from script_core.live_index import tape
from script_core.pooled_key8 import HEADER, LIMIT, PooledKey8, spread

ENTRY = "script/run_prefix_delay.py"
ARMS = ("E30", "S600", "L600")


def eligible(bounds, n):
    if not bounds:
        return False
    a, b = bounds
    return 1 <= b - a <= 60 and b >= 192 and b + 600 < n - 1 and int(b) == b


def inputs(base, src):
    old = Path(read(src / "protocol.json")["key8"])
    original = {}
    gold = {}
    for part in sorted(old.glob("part-*")):
        reader.clean.verify(part)
        original.update(read(part / "queries.json"))
        gold.update(read(Path(read(part / "protocol.json")["old"]) / "evaluation.json"))
    queries = read(src / "queries.json")
    cases = {}
    labels = {}
    anchor = {}
    for rec in read(base / "captures.json"):
        k = rec["key"]
        ref = read(src / "shards/s0" / (k + ".json"))
        assert list(queries[k]) == ref["uids"] == list(original[k])
        stops = {}
        for i, (u, q) in enumerate(original[k].items()):
            assert q["query"] == queries[k][u] and gold[u]["video"] == k
            b = gold[u]["bounds"]
            if eligible(b, rec["n"]):
                stops[u] = int(b[1]) + 30
                labels[u] = gold[u]
                anchor[u] = ref["choices"]["i4"][i]
        assert stops
        cases[k] = {"stems": queries[k], "early": stops, "n": rec["n"]}
    spec = profile(base, "capture")
    assert len(cases) == spec.videos and len(labels) == spec.eligible
    return cases, labels, anchor


def prepare(out, base, src):
    reader.clean.verify(src)
    assert read(src / "report.json")["exact"]
    cases, _, _ = inputs(base, src)
    out.mkdir()
    (out / "tapes").mkdir()
    for rec in read(base / "captures.json"):
        k = rec["key"]
        path = base / (k + ".tape")
        assert reader.sha(path) == rec["sha"]
        (out / "tapes" / k).symlink_to(path)
    write(
        out / "protocol.json",
        {
            "at": reader.now(),
            "base": str(base),
            "source": str(src),
            "clip": read(src / "protocol.json")["clip"],
        },
    )
    write(out / "cases.json", cases)
    assert profile(out.parent) == profile(base, "capture")
    freeze(out, design=profile(out.parent).delay)


def positions(sites, early, arm):
    if arm not in ARMS or len(sites) != 192 or sites != sorted(set(sites)):
        raise ValueError("bad slots or arm")
    if arm == "S600":
        ids = [i for i, t in enumerate(sites) if t < early]
        if len(ids) < 16 or not {sites[i] for i in ids} <= set(spread(early, 192)):
            raise ValueError("insufficient survivors or noncausal slots")
        return ids
    return list(range(192))


def schedule(case):
    events = {}
    for uid, n in case["early"].items():
        for a in ARMS:
            events.setdefault(n + (0 if a == "E30" else 570), []).append((uid, a))
    return events


def work(out):
    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise ValueError("use supervisor")
    reader.clean.verify(out)
    import torch
    import torch.nn.functional as F
    from transformers import CLIPModel, CLIPProcessor

    path = read(out / "protocol.json")["clip"]
    folder = out / "shards/s0"
    folder.mkdir(parents=True)
    net = (
        CLIPModel.from_pretrained(path, dtype=torch.float16, local_files_only=True)
        .eval()
        .to("cuda")
    )
    proc = CLIPProcessor.from_pretrained(path, local_files_only=True, use_fast=False)

    def encode(images):
        pixels = proc(images=images, return_tensors="pt").pixel_values.to(
            "cuda", dtype=net.dtype
        )
        return net.get_image_features(pixel_values=pixels).cpu().numpy()

    with torch.inference_mode():
        for i, (k, case) in enumerate(read(out / "cases.json").items(), 1):
            uids = list(case["stems"])
            tok = proc(
                text=list(case["stems"].values()),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            ).to("cuda")
            text = F.normalize(net.get_text_features(**tok).float())
            x = PooledKey8()
            events = schedule(case)
            results = {u: {} for u in case["early"]}
            archive = folder / k
            archive.mkdir()
            peak = 0
            with (out / "tapes" / k).open("rb") as f:
                for packet in tape(f):
                    if packet is not None:
                        assert HEADER.unpack_from(packet)[0] // 1000 == x.n
                    x.push(packet, encode)
                    peak = max(peak, x.size)
                    if x.n not in events and x.n != case["n"]:
                        continue
                    x.flush(encode)
                    peak = max(peak, x.size)
                    x = PooledKey8.restore(x.dump())
                    sites = list(x.entries)
                    matrix = F.normalize(
                        torch.from_numpy(x.matrix()).to("cuda", dtype=torch.float32)
                    )
                    scores = (text @ matrix.T).cpu().numpy()
                    assert np.isfinite(scores).all()
                    packets = list(x.entries.values())
                    times = [HEADER.unpack_from(v)[0] / 1000 for v in packets]
                    assert [int(t) for t in times] == sites
                    if x.n == case["n"]:
                        for uid, item in results.items():
                            item["endpoint"] = top16(
                                times, scores[uids.index(uid)], range(192)
                            )
                    for uid, a in events.get(x.n, []):
                        ids = positions(sites, case["early"][uid], a)
                        chosen = top16(times, scores[uids.index(uid)], ids)
                        results[uid][a] = {
                            "n": x.n,
                            "pool": [times[j] for j in ids],
                            "chosen": chosen,
                        }
                        for t in chosen:
                            v = packets[times.index(t)]
                            stamp, n = HEADER.unpack_from(v)
                            file = archive / (str(stamp) + ".jpg")
                            rgb = v[8 : 8 + n]
                            if file.exists():
                                assert file.read_bytes() == rgb
                            else:
                                file.write_bytes(rgb)
            assert peak <= LIMIT and x.n == case["n"]
            assert all(
                set(item) == set(ARMS) | {"endpoint"} for item in results.values()
            )
            write(
                folder / (k + ".json"),
                {
                    "peak": peak,
                    "cases": results,
                    "hashes": {p.name: reader.sha(p) for p in archive.iterdir()},
                },
            )
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "completed": i,
                    "planned": len(read(out / "cases.json")),
                    "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                },
            )


def report(out):
    reader.clean.verify(out)
    assert profile(out) == profile(out.parent)
    p = read(out / "protocol.json")
    cases, labels, anchor = inputs(Path(p["base"]), Path(p["source"]))
    assert cases == read(out / "cases.json")
    folder = out / "shards/s0"
    peak = 0
    changed = 0
    rows = {}
    for k, case in cases.items():
        rec = read(folder / (k + ".json"))
        peak = max(peak, rec["peak"])
        assert rec["hashes"] == {f.name: reader.sha(f) for f in (folder / k).iterdir()}
        for uid, n in case["early"].items():
            r = rec["cases"][uid]
            changed += r["endpoint"] != anchor[uid]
            lo, hi = labels[uid]["bounds"]
            rows[uid] = {}
            for a in ARMS:
                z = r[a]
                stop = n + (0 if a == "E30" else 570)
                sites = spread(stop, 192)
                assert z["n"] == stop and [int(t) for t in z["pool"]] == [
                    sites[j] for j in positions(sites, n, a)
                ]
                assert (
                    z["chosen"] == sorted(set(z["chosen"]))
                    and len(z["chosen"]) == 16
                    and set(z["chosen"]) <= set(z["pool"])
                )
                rows[uid][a] = [
                    any(lo <= t < hi for t in z[field]) for field in ("pool", "chosen")
                ]
            assert set(r["S600"]["pool"]) == set(r["L600"]["pool"]) & set(
                r["E30"]["pool"]
            )
            assert rows[uid]["S600"][0] == rows[uid]["L600"][0]
    stats = {a: [sum(v[a][j] for v in rows.values()) for j in (0, 1)] for a in ARMS}
    assert peak <= LIMIT and len(rows) == profile(out).eligible
    write(
        out / "report.json",
        {
            "complete": True,
            "at": reader.now(),
            "peak": peak,
            "endpoint_changes": changed,
            "hits": stats,
            "rows": rows,
        },
    )
    print(peak, changed, stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--gpu", choices=["0123", "02", "13"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root, a.base.resolve(), a.source.resolve())
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 5120
        reader.supervise(root, list(a.gpu))
    elif a.cmd == "work":
        work(root)
    else:
        report(root)
