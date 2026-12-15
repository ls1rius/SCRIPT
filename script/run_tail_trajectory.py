"""Every-second W32 trajectory with four independent causal streams per worker."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_suffix_coverage import PART_MAP, read, reader, write
from script.run_recent_video import freeze, tape
from script_core.eager_tail import EagerTail
from script_core.sealed_index import DIM, HEADER, decode

DESIGN = "48f0951fb54d75f0e15d37f371c42e87172e21afa5d266e3b0c80192ee723e40"
ENTRY = "script/run_tail_trajectory.py"
LEASE = 5120


def prepare(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    assert reader.sha(ROOT / spec["previous"] / "choices.jsonl") == spec["previous_sha"]
    cfg = read(ROOT / spec["input"] / "design.json")
    labels = {r["uid"]: r for r in read(ROOT / cfg["labels"])["rows"]}
    cases = {}
    paths = {}
    clips = set()
    for g, parts in PART_MAP.items():
        for part in parts:
            d = ROOT / cfg["sources"][g] / part / "gpu-32"
            reader.clean.verify(d)
            clips.add(read(d / "protocol.json")["clip"])
            for k, c in read(d / "cases.json").items():
                if not c["asks"]:
                    continue
                assert k not in cases
                paths[k] = (d / "tapes" / k).resolve(strict=True)
                asks = {}
                for u, q in c["asks"].items():
                    r = labels[u]
                    end = int(r["interval"][1])
                    assert (
                        r["key"] == k and not r["clock"] and 192 <= end <= c["n"] - 601
                    )
                    asks[u] = {"end": end, "stem": q["stem"]}
                cases[k] = {
                    "n": c["n"],
                    "asks": asks,
                    "source": str(d),
                    "group": g,
                    "stops": sorted(
                        int(x.split(".")[0])
                        for x in read(d / "shards/s0" / (k + ".json"))["hashes"]
                    ),
                }
    assert (
        len(cases) == 81
        and len(clips) == 1
        and sum(len(c["asks"]) for c in cases.values()) == 556
    )
    parts = [{}, {}, {}]
    loads = [0, 0, 0]
    for k, c in sorted(cases.items(), key=lambda x: -x[1]["n"]):
        i = loads.index(min(loads))
        parts[i][k] = c
        loads[i] += c["n"]
    for i, part in enumerate(parts):
        d = root / f"gpu-{i}"
        (d / "tapes").mkdir(parents=True)
        for k in part:
            (d / "tapes" / k).symlink_to(paths[k])
        write(d / "cases.json", part)
        write(
            d / "protocol.json",
            {
                "n": len(part),
                "lease_mib": LEASE,
                "clip": next(iter(clips)),
                "at": reader.now(),
                "arrivals": loads[i],
            },
        )
        freeze(d, design=DESIGN)
        print(i, len(part), loads[i], flush=True)


class Trial:
    """Evaluation logs are write-only outputs. Each writer sees one current packet."""

    def __init__(self, d, k, c, submit):
        self.k = k
        self.c = c
        self.x = EagerTail()
        self.handle = (d / "tapes" / k).open("rb")
        self.packets = tape(self.handle)
        self.stops = set(c["stops"])
        self.hashes = {}
        n = c["n"]
        self.times = np.empty(n, dtype=np.int64)
        self.sizes = np.empty(n, dtype=np.int32)
        self.lengths = np.empty(n, dtype=np.int32)
        self.keys = np.empty((n, DIM), dtype=np.int8)
        self.uids = list(c["asks"])
        self.queries = [submit(c["asks"][u]["stem"]) for u in self.uids]
        self.starts = [c["asks"][u]["end"] for u in self.uids]
        self.scores = np.full((len(self.uids), 601, 192), np.nan, dtype=np.float32)

    def advance(self, pkt, vector, project):
        x = self.x
        j = x.n
        value = x.arrive(pkt, vector)
        self.keys[j] = np.frombuffer(value[-DIM:], dtype=np.int8)
        self.times[j] = HEADER.unpack_from(value)[0]
        self.sizes[j] = x.size
        self.lengths[j] = len(value)
        if x.n in self.stops:
            self.hashes[f"{x.n}.bin"] = hashlib.sha256(x.dump()).hexdigest()
        active = [i for i, end in enumerate(self.starts) if end <= x.n <= end + 600]
        if active:
            for i, v in zip(
                active,
                project(x.matrix(), [self.queries[i] for i in active]),
                strict=True,
            ):
                self.scores[i, x.n - self.starts[i]] = v
        return x.n == self.c["n"]

    def save(self, folder):
        assert next(self.packets, False) is False and np.isfinite(self.scores).all()
        self.handle.close()
        path = folder / (self.k + ".npz")
        assert len(self.hashes) == len(self.stops)
        np.savez(
            path,
            keys=self.keys,
            times=self.times,
            sizes=self.sizes,
            lengths=self.lengths,
            scores=self.scores,
            queries=np.vstack([v.cpu().numpy() for v in self.queries]),
            uids=np.array(self.uids),
        )
        write(
            folder / (self.k + ".json"),
            {
                "sha": reader.sha(path),
                "hashes": self.hashes,
                "peak_bytes": int(self.sizes.max()),
                "n": self.x.n,
                "at": reader.now(),
            },
        )


def work(out):
    if ROOT != out / "runtime" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ).startswith("GPU-"):
        raise RuntimeError("use supervisor")
    reader.clean.verify(out)
    import torch
    import torch.nn.functional as F
    from transformers import CLIPModel, CLIPProcessor

    folder = out / "shards/s0"
    folder.mkdir(parents=True)
    path = read(out / "protocol.json")["clip"]
    net = (
        CLIPModel.from_pretrained(path, dtype=torch.float16, local_files_only=True)
        .eval()
        .to("cuda")
    )
    proc = CLIPProcessor.from_pretrained(path, local_files_only=True, use_fast=False)

    def submit(stem):
        tok = proc(
            text=[stem],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to("cuda")
        return F.normalize(net.get_text_features(**tok).float())

    def project(matrix, queries):
        keys = F.normalize(torch.from_numpy(matrix).to("cuda", dtype=torch.float32))
        return [(v @ keys.T).cpu().numpy()[0] for v in queries]

    cases = read(out / "cases.json")
    todo = iter(cases.items())
    active = []
    done = steps = total = 0
    with torch.inference_mode():
        while done < len(cases):
            while len(active) < 4:
                pair = next(todo, None)
                if pair is None:
                    break
                active.append(Trial(out, *pair, submit))
            packets = [next(r.packets) for r in active]
            imgs = [decode(p[8:]) for p in packets]
            pixels = proc(
                images=imgs + [imgs[-1]] * (4 - len(imgs)), return_tensors="pt"
            ).pixel_values.to("cuda", dtype=net.dtype)
            vecs = net.get_image_features(pixel_values=pixels).cpu().numpy()
            remaining = []
            for r, pkt, v in zip(active, packets, vecs[: len(active)], strict=True):
                total += 1
                if r.advance(pkt, v, project):
                    r.save(folder)
                    done += 1
                    print(done, r.k, r.x.n, flush=True)
                else:
                    remaining.append(r)
            steps += 1
            if steps % 100 == 1 or len(active) != len(remaining):
                write(
                    folder / "progress.json",
                    {
                        "at": reader.now(),
                        "completed": done,
                        "planned": len(cases),
                        "arrivals": total,
                        "steps": steps,
                        "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                    },
                )
            active = remaining
    assert total == read(out / "protocol.json")["arrivals"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "work", "supervise"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    out = a.out.resolve()
    if a.cmd == "prepare":
        prepare(out)
    elif a.cmd == "supervise":
        assert a.gpu and reader.sha(out / "design.json") == DESIGN
        reader.ROOT = out / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = LEASE
        reader.supervise(out, list(a.gpu))
    else:
        work(out)
