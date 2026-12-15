"""CLIP L/14 fp16 int8 keys for every packet of sealed one-Hz tapes (generic version of plan_holdout_replay keys).

  supervise: one shared lease (default 5120 MiB) among physical GPUs 0,1,3, then runs work.
  work:      encodes tapes listed in <dir>/captures.json (rows without 'failed') into <dir>/keys/<key>.npz.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_stream_probe import read, write, reader
from script.plan_holdout_replay import clip_path

LEASE_MIB = 5120


def work(d):
    assert os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-")
    import torch
    from transformers import CLIPModel, CLIPProcessor
    from script.cache_merge_inputs import tape, HEADER, decode, quantize

    path = clip_path()
    model = CLIPModel.from_pretrained(path, torch_dtype=torch.float16, local_files_only=True).eval().to("cuda")
    proc = CLIPProcessor.from_pretrained(path, local_files_only=True, use_fast=False)
    out = d / "keys"
    out.mkdir(exist_ok=True)
    rows = [r for r in read(d / "captures.json") if "failed" not in r]
    hashes = read(out / "hashes.json") if (out / "hashes.json").exists() else {}
    seconds, start, total = 0.0, time.monotonic(), 0
    with torch.inference_mode():
        for r in rows:
            k = r["key"]
            if k in hashes:
                total += r["n"]
                continue
            f = d / "tapes" / (k + ".tape")
            assert reader.sha(f) == r["sha"]
            ts = np.empty(r["n"], np.int64)
            result = np.empty((r["n"], 768), np.int8)
            batch = []

            def flush():
                nonlocal seconds
                if not batch:
                    return
                ids, pixels = zip(*batch)
                x = proc(images=list(pixels), return_tensors="pt").pixel_values.to("cuda", dtype=model.dtype)
                torch.cuda.synchronize()
                tick = time.monotonic()
                y = model.get_image_features(pixel_values=x).cpu().numpy()
                seconds += time.monotonic() - tick
                result[list(ids)] = np.stack([quantize(v) for v in y])
                batch.clear()

            i = -1
            with f.open("rb") as stream:
                for i, p in enumerate(tape(stream)):
                    t, size = HEADER.unpack_from(p)
                    assert len(p) == 8 + size and (i == 0 or t > ts[i - 1])
                    ts[i] = t
                    batch.append((i, decode(p[8:])))
                    if len(batch) == 32:
                        flush()
            flush()
            assert i + 1 == r["n"]
            g = out / (k + ".npz")
            np.savez(g, ts=ts, keys=result)
            hashes[k] = reader.sha(g)
            total += r["n"]
            write(out / "hashes.json", hashes)
            write(out / "progress.json", dict(
                at=reader.now(), completed=len(hashes), planned=len(rows), arrivals=total,
                elapsed=time.monotonic() - start, forward_and_transfer=seconds,
                peak_mib=torch.cuda.max_memory_allocated() // 2**20))
    assert len(hashes) == len(rows)


def supervise(d, gpus):
    from script.gpu_queue import acquire

    control = d / "keys_control"
    control.mkdir()
    update = lambda state, **v: write(control / "queue_status.json",
                                      dict(at=reader.now(), state=state, controller_pid=os.getpid(), **v))
    try:
        policy = dict(preference=list(gpus), minimum_free_mib=LEASE_MIB, stable_observations=3)
        update("waiting_for_gpu")
        with acquire(policy, lambda x: update("waiting_for_gpu", **x)) as (lease, _):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=lease["uuid"], HF_HUB_OFFLINE="1",
                       TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="4", PYTHONPATH=str(ROOT))
            with (control / "worker.log").open("x") as log:
                child = subprocess.Popen([sys.executable, str(Path(__file__)), "work", "--dir", str(d)],
                                         cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                while child.poll() is None:
                    p = d / "keys/progress.json"
                    update("running", gpu=lease, worker_pid=child.pid, progress=read(p) if p.exists() else None)
                    time.sleep(15)
            if child.returncode:
                raise RuntimeError(f"worker exited {child.returncode}")
        update("complete")
    except BaseException as e:
        update("failed", error=repr(e))
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["supervise", "work"])
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--gpu", choices=["013"])
    a = p.parse_args()
    d = a.dir.resolve()
    if a.mode == "supervise":
        assert a.gpu == "013"
        supervise(d, list(a.gpu))
    else:
        work(d)
