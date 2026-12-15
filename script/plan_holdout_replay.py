"""Held-out replication of the frozen same-cue on-demand replay rule.

Stages (all from the project root with the vts interpreter):
  verify-old  CPU. Re-derive stored set, S order and route() output on the 83
              development videos and compare with the sealed historical files.
  keys        supervise | work. CLIP L/14 fp16 int8 keys for held-out tapes,
              one shared lease among physical GPUs 0,1,3.
  text        CPU fp32 CLIP text features for held-out prompts.
  plan        CPU. Arms E, S, M, D and trigger per question, sealed.
  prepare     Reader jobs for the frozen 7B stream probe.
  report      After every reader shard closed.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_stream_probe import prepare as probe_prepare, read, write, reader
from script_core.online_retention import spread
from script_core.stream_access import route

LV = ROOT / "workdirs/online-history-20261213-r1/lv.jsonl"
ALT = ROOT / "workdirs/online-lv-altcue-20261214-r1"
ACCESS = ROOT / "workdirs/stream-replay-access-20261214-r1"
DENSE = ROOT / "workdirs/online-lv-continuous-20261214-r1"
EXPAND = ROOT / "workdirs/online-lv-expand-20261214-r1"
REPLAY = ROOT / "workdirs/stream-replay-qa-20261214-r1"
CLIP = None  # resolved from the historical protocol
COUNT = 169
LEASE_MIB = 5120


def clip_path():
    return Path(read(DENSE / "gpu/protocol.json")["clip"])


def stored(n):
    return spread(n, COUNT)


def fixed_orders(keys, text):
    """audit_lv_altcue.rebuild arms Q and M on the stored keys only."""
    cos = (keys @ text.T) / np.linalg.norm(keys, axis=1)[:, None] / np.linalg.norm(text, axis=1)
    _, idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    cos = cos[idx][inv.reshape(-1)]
    z = (cos - cos.mean(0)) / cos.std(0).clip(1e-10)
    q = z[:, 0]
    peak = np.max(z[:, 1:], axis=1)
    order = lambda s: sorted(range(len(q)), key=lambda j: -s[j])
    return dict(Q=order(q), M=order(q + peak / 2))


def split(prompt):
    parts = re.split(r"\n\([ABCD]\) ", prompt)
    assert len(parts) == 5
    assert prompt == parts[0] + "".join("\n(" + a + ") " + x for a, x in zip("ABCD", parts[1:]))
    return parts


def plan_video(keys, vectors, prompts):
    """keys: (n,768) int8 for every one-Hz arrival; vectors: text->768; prompts: uid->prompt."""
    n = len(keys)
    ids = stored(n)
    sk = keys[ids].astype(float)
    us = sorted(prompts)
    texts, base, s_orders = [], [], []
    for u in us:
        parts = split(prompts[u])
        bits = [parts[0].strip()] + parts[:0:-1]
        f = fixed_orders(sk, np.stack([vectors[t] for t in bits]))
        base.append([ids[j] for j in f["Q"][:16]])
        s_orders.append([ids[j] for j in f["M"][:16]])
        texts.append([vectors[t] for t in [parts[0].strip()] + sorted(x.strip() for x in parts[1:])])
    tick = time.process_time()
    plans = route(keys, np.stack(texts), ids, base, [(i + 1) % len(us) for i in range(len(us))])
    cpu = time.process_time() - tick
    out = {}
    for u, a, s in zip(us, plans, s_orders):
        out[u] = dict(a, S=s)
    return out, ids, cpu


def verify_old(d):
    """Equivalence of this re-implementation with the sealed development files."""
    jobs = read(ALT / "jobs.json")
    orders = read(ALT / "orders.json")
    access = read(ACCESS / "access.json")
    prompts = read(ROOT / read(ALT / "design.json")["qa"] / "queries.json")
    from script.run_lv_expand import Expanded

    with np.load(ALT / "text.npz") as z:
        vectors = dict(zip(z["texts"].tolist(), z["features"].astype(float)))
    stats = dict(videos=0, questions=0, stored_equal=0, S_equal=0, route_equal=0, trigger_equal=0, E_equal=0)
    for k, v in read(EXPAND / "sealed.json")["results"].items():
        obj = Expanded.restore((EXPAND / "states" / k).read_bytes())
        ids = sorted(obj.images.ordinal(i) for i in range(COUNT))
        with np.load(DENSE / "gpu/shards/s0" / (k + ".npz")) as z:
            keys = z["keys"]
        stats["videos"] += 1
        stats["stored_equal"] += ids == stored(len(keys))
        us = {u: prompts["journal_" + k][u]["prompt"] for u, x in jobs.items() if x["key"] == k}
        if not us:
            continue
        got, _, _ = plan_video(keys, vectors, us)
        for u, g in got.items():
            a = access[u]
            stats["questions"] += 1
            want_s = [ids[j] for j in orders[u]["arms"]["M"][:16]]
            stats["S_equal"] += g["S"] == want_s
            stats["route_equal"] += all(g[b] == a[b] for b in "DMUX") and g["witnesses"] == a["witnesses"]
            stats["trigger_equal"] += g["trigger"] == a["trigger"]
            stats["E_equal"] += sorted(g["E"]) == sorted(a["E"])
    print(stats, flush=True)
    write(d / "verify_old.json", stats)
    assert stats["videos"] == 83 and stats["questions"] == 1096
    assert stats["stored_equal"] == 83 and stats["S_equal"] == stats["trigger_equal"] == 1096


def held_out():
    from script_core.clock_query import target

    tapes = read(ROOT / "workdirs/stream-holdout-replay-20261214-r1/tapes/captures.json")
    keys = {r["key"] for r in tapes}
    rows = {}
    for line in LV.read_text().splitlines():
        x = json.loads(line)
        if x["key"] not in keys:
            continue
        for q in x["qa"]:
            stem = q["question"].split("\n")[0]
            if target(stem) is None:
                rows[q["uid"]] = dict(key=x["key"], prompt=q["question"])
    assert len(keys) == 20 and len(rows) == 245
    return rows


# ---------------------------------------------------------------- keys (GPU)

def keys_work(d):
    assert os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-")
    import torch
    from transformers import CLIPModel, CLIPProcessor
    from script.cache_merge_inputs import tape, HEADER, decode, quantize

    path = clip_path()
    model = CLIPModel.from_pretrained(path, torch_dtype=torch.float16, local_files_only=True).eval().to("cuda")
    proc = CLIPProcessor.from_pretrained(path, local_files_only=True, use_fast=False)
    out = d / "keys"
    out.mkdir(exist_ok=True)
    rows = read(d / "tapes/captures.json")
    hashes = read(out / "hashes.json") if (out / "hashes.json").exists() else {}
    seconds = 0.0
    start = time.monotonic()
    total = 0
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
            assert np.all(np.max(np.abs(result.astype(np.int16)), axis=1) == 127)
            g = out / (k + ".npz")
            np.savez(g, ts=ts, keys=result)
            hashes[k] = reader.sha(g)
            total += r["n"]
            write(out / "hashes.json", hashes)
            write(out / "progress.json", dict(
                at=reader.now(), completed=len(hashes), planned=20, arrivals=total,
                elapsed=time.monotonic() - start, forward_and_transfer=seconds,
                peak_mib=torch.cuda.max_memory_allocated() // 2**20))
            print(k, len(hashes), total, flush=True)
    assert len(hashes) == 20 and total == 75544


def keys_supervise(d, gpus):
    from script.gpu_queue import acquire

    control = d / "keys_control"
    control.mkdir()
    update = lambda state, **v: write(control / "queue_status.json", dict(at=reader.now(), state=state, controller_pid=os.getpid(), **v))
    try:
        policy = dict(preference=list(gpus), minimum_free_mib=LEASE_MIB, stable_observations=3)
        update("waiting_for_gpu")
        with acquire(policy, lambda x: update("waiting_for_gpu", **x)) as (lease, _):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=lease["uuid"], HF_HUB_OFFLINE="1",
                       TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="4", PYTHONPATH=str(ROOT))
            with (control / "worker.log").open("x") as log:
                child = subprocess.Popen([sys.executable, str(Path(__file__)), "keys", "work", "--out", str(d)],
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


# ---------------------------------------------------------------- text, plan

def text(d):
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    import torch
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer

    rows = held_out()
    texts = set()
    for r in rows.values():
        parts = split(r["prompt"])
        texts |= {parts[0].strip(), *parts[1:], *(x.strip() for x in parts[1:])}
    texts = sorted(texts)
    torch.set_num_threads(8)
    path = clip_path()
    model = CLIPTextModelWithProjection.from_pretrained(path, local_files_only=True).eval()
    tok = CLIPTokenizer.from_pretrained(path, local_files_only=True)
    ids = tok(texts, truncation=False, verbose=False)["input_ids"]
    seq = sorted(range(len(texts)), key=lambda i: len(ids[i]))
    feats = np.zeros((len(texts), 768), np.float32)
    tick = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(seq), 64):
            j = seq[i:i + 64]
            b = tok([texts[x] for x in j], padding=True, max_length=77, truncation=True, return_tensors="pt")
            feats[j] = torch.nn.functional.normalize(model(**b).text_embeds.float()).numpy()
    np.savez(d / "text.npz", texts=texts, features=feats)
    write(d / "text_seal.json", dict(sha=reader.sha(d / "text.npz"), seconds=time.monotonic() - tick,
                                     count=len(texts), truncated=sum(len(x) > 77 for x in ids)))


def plan(d):
    rows = held_out()
    hashes = read(d / "keys/hashes.json")
    with np.load(d / "text.npz") as z:
        vectors = dict(zip(z["texts"].tolist(), z["features"].astype(float)))
    data, costs = {}, {}
    for k in sorted(hashes):
        f = d / "keys" / (k + ".npz")
        assert reader.sha(f) == hashes[k]
        with np.load(f) as z:
            keys, ts = z["keys"], z["ts"]
        prompts = {u: r["prompt"] for u, r in rows.items() if r["key"] == k}
        got, ids, cpu = plan_video(keys, vectors, prompts)
        costs[k] = dict(n=len(keys), questions=len(prompts), route_cpu=cpu, index_bytes=len(keys) * (768 + 4 + 8))
        for u, g in got.items():
            data[u] = dict(key=k, **g)
    assert len(data) == 245
    write(d / "access.json", data)
    write(d / "access_seal.json", dict(sha=reader.sha(d / "access.json"), costs=costs,
                                       triggers=sum(v["trigger"] for v in data.values())))
    print(len(data), sum(v["trigger"] for v in data.values()), flush=True)


def prepare(d):
    rows = held_out()
    seal = read(d / "access_seal.json")
    assert reader.sha(d / "access.json") == seal["sha"]
    plans = read(d / "access.json")
    from script.run_stream_probe import replay_packets

    links = d / "banks"
    links.mkdir()
    old_ref = read(REPLAY / "7b/reference.json")
    old_q = read(REPLAY / "7b/queries.json")
    (anchor_bank,) = [b for b, j in old_q.items() if "anchor" in j]
    jobs, banks = {anchor_bank: {"anchor": old_q[anchor_bank]["anchor"]}}, {}
    banks[anchor_bank] = (REPLAY / "7b/banks" / anchor_bank).resolve(strict=True)
    views_total = 0
    for k in sorted({v["key"] for v in plans.values()}):
        bank = "stream_" + k
        p = links / bank
        p.symlink_to((d / "tapes" / (k + ".tape")).resolve(strict=True))
        banks[bank] = p
        n, t, _ = replay_packets(p)
        with np.load(d / "keys" / (k + ".npz")) as z:
            assert n == len(z["ts"]) and np.array_equal(z["ts"], np.rint(np.array(t) * 1000))
        for u in sorted(u for u, v in plans.items() if v["key"] == k):
            v = plans[u]
            seqs = {a: sorted(t[i] for i in v[a]) for a in "ESM"}
            if v["trigger"]:
                seqs["D"] = sorted(t[i] for i in v["D"])
            unique, views = {}, {}
            for a, s in seqs.items():
                tag = unique.setdefault(tuple(s), a)
                if tag == a:
                    views[a] = s
            alias = {a: unique[tuple(s)] for a, s in seqs.items()}
            views_total += len(views)
            jobs.setdefault(bank, {})[u] = dict(prompt=rows[u]["prompt"], views=views, aliases=alias)
    write(d / "aliases.json", {u: j["aliases"] for b in jobs.values() for u, j in b.items() if u != "anchor"})
    for b in jobs.values():
        for j in b.values():
            j.pop("aliases", None)
    print("views", views_total, flush=True)
    probe_prepare(d, jobs, banks, old_ref)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["verify-old", "keys", "text", "plan", "prepare"])
    p.add_argument("mode", nargs="?", default="")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["013"])
    a = p.parse_args()
    d = a.out.resolve()
    if a.stage == "keys":
        if a.mode == "supervise":
            assert a.gpu == "013"
            keys_supervise(d, list(a.gpu))
        else:
            keys_work(d)
    else:
        {"verify-old": verify_old, "text": text, "plan": plan, "prepare": prepare}[a.stage](d)
