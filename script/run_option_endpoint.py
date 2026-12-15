"""Single-question endpoint transfer to the remaining LVBench Key8 banks."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_prefix_options import select
from script.run_key8 import Key8, freeze, read, reader, top16, write
from script_core.clock_query import target
from script_core.delay_protocol import PILOT, REPLICA, profile
from script_core.prefix_probe import NEUTRAL, options

ENTRY = "script/run_option_endpoint.py"
DESIGN = "e24951aa5ab0c6bfeb34550cb78fe7795ff3e54565a06f1f5f413535a8307e5f"


def source(base, pilot, replica):
    exclude = set()
    for root, spec in [(pilot, PILOT), (replica, REPLICA)]:
        reader.clean.verify(root)
        assert profile(root) == spec
        keys = set(read(root / "cases.json"))
        assert len(keys) == spec.videos and not keys & exclude
        exclude.update(keys)
    queries = {}
    selected = {}
    files = {}
    for part in sorted(base.glob("part-*")):
        reader.clean.verify(part)
        for k, qs in read(part / "queries.json").items():
            if k in exclude:
                continue
            assert k not in queries
            queries[k] = {u: q["query"] for u, q in qs.items()}
            selected[k] = {
                u: options(q["query"], q["prompt"])
                for u, q in qs.items()
                if target(q["query"]) is None
            }
            files[k] = part
    assert (
        len(queries) == 43
        and sum(map(len, queries.values())) == 678
        and sum(map(len, selected.values())) == 583
        and all(selected.values())
    )
    return queries, selected, files


def prepare(out, base, pilot, replica):
    reader.clean.verify(base / "gpu")
    assert read(base / "report.json")["complete"]
    queries, selected, files = source(base, pilot, replica)
    out.mkdir()
    (out / "banks").mkdir()
    for k, part in files.items():
        (out / "banks" / k).symlink_to((part / "banks" / k).resolve())
    write(out / "queries.json", queries)
    write(out / "options.json", selected)
    write(
        out / "protocol.json",
        {
            "base": str(base),
            "pilot": str(pilot),
            "replica": str(replica),
            "clip": read(base / "gpu/protocol.json")["clip"],
            "at": reader.now(),
        },
    )
    freeze(out, design=DESIGN)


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

    def encode(texts):
        tok = proc(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to("cuda")
        return F.normalize(net.get_text_features(**tok).float())

    queries = read(out / "queries.json")
    selected = read(out / "options.json")
    with torch.inference_mode():
        generic = encode(list(NEUTRAL))
        for i, (k, q) in enumerate(queries.items(), 1):
            bank = Key8.restore((out / "banks" / k).read_bytes())
            keys = F.normalize(
                torch.from_numpy(bank.matrix()).to("cuda", dtype=torch.float32)
            )
            times = bank.times()
            batch = (encode(list(q.values())) @ keys.T).cpu().numpy()
            baseline = {u: top16(times, v, range(192)) for u, v in zip(q, batch)}
            rows = {}
            for u, opts in selected[k].items():
                sim = (
                    torch.cat(
                        [v @ keys.T for v in (encode([q[u]]), encode(opts), generic)]
                    )
                    .cpu()
                    .numpy()
                )
                rows[u] = {"chosen": select(times, sim), "scores": sim.tolist()}
            write(folder / (k + ".json"), {"rows": rows, "batch": baseline})
            write(
                folder / "progress.json",
                {
                    "at": reader.now(),
                    "planned": len(queries),
                    "completed": i,
                    "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "work", "supervise"])
    p.add_argument("--out", type=Path, required=True)
    for k in ("base", "pilot", "replica"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root, a.base.resolve(), a.pilot.resolve(), a.replica.resolve())
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 5120
        reader.supervise(root, list(a.gpu))
    else:
        work(root)
