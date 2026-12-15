"""Video-MME long validation of the frozen replay rules (see workdirs/stream-videomme-replay-20261214-r1/design.json).

  text      CPU fp32 CLIP text features for the cohort prompts
  plan      E, S, M, D, witnesses and same-cue trigger per question, sealed
  prepare1  phase-1 reader job: E, S, M (identical views shared)
"""

import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plan_holdout_replay import REPLAY, clip_path, plan_video, split
from script.run_stream_probe import prepare as probe_prepare, read, write, reader, replay_packets

MANIFEST = ROOT / "workdirs/stream-videomme-manifest-20261214-r1"


def questions():
    from script_core.clock_query import target

    ok = {r["key"] for r in read(MANIFEST / "captures.json") if "failed" not in r}
    out = {}
    for line in (MANIFEST / "test.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["duration"] != "long" or r["videoID"] not in ok:
            continue
        stem = r["question"].strip()
        if target(stem) is not None:
            continue
        opts = []
        for letter, o in zip("ABCD", r["options"]):
            m = re.match(r"^\s*([A-D])[\.\)]\s*(.*)$", o, re.S)
            assert m and m[1] == letter, o
            opts.append(m[2].strip().replace("\n", " "))
        prompt = stem.replace("\n", " ") + "".join(f"\n({a}) {x}" for a, x in zip("ABCD", opts))
        split(prompt)
        out[r["question_id"]] = dict(key=r["videoID"], prompt=prompt, task=r["task_type"])
    return out


def text(d):
    import os
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    import torch
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer

    rows = questions()
    texts = set()
    for r in rows.values():
        parts = split(r["prompt"])
        texts |= {parts[0].strip(), *(x.strip() for x in parts[1:])}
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
    write(d / "questions.json", rows)
    write(d / "text_seal.json", dict(sha=reader.sha(d / "text.npz"), questions=len(rows),
                                     seconds=time.monotonic() - tick, count=len(texts),
                                     truncated=sum(len(x) > 77 for x in ids)))
    print(len(rows), len(texts), flush=True)


def plan(d):
    rows = read(d / "questions.json")
    hashes = read(MANIFEST / "keys/hashes.json")
    with np.load(d / "text.npz") as z:
        vectors = dict(zip(z["texts"].tolist(), z["features"].astype(float)))
    data, costs = {}, {}
    for k in sorted({r["key"] for r in rows.values()}):
        f = MANIFEST / "keys" / (k + ".npz")
        assert reader.sha(f) == hashes[k]
        with np.load(f) as z:
            keys = z["keys"]
        prompts = {u: r["prompt"] for u, r in rows.items() if r["key"] == k}
        got, ids, cpu = plan_video(keys, vectors, prompts)
        costs[k] = dict(n=len(keys), questions=len(prompts), route_cpu=cpu)
        for u, g in got.items():
            data[u] = dict(key=k, **g)
    write(d / "access.json", data)
    write(d / "access_seal.json", dict(sha=reader.sha(d / "access.json"), costs=costs, questions=len(data),
                                       triggers=sum(v["trigger"] for v in data.values()),
                                       witnessed=sum(bool(v["witnesses"]) for v in data.values())))
    print(len(data), sum(v["trigger"] for v in data.values()), flush=True)


def prepare1(d):
    rows = read(d / "questions.json")
    plans = read(d / "access.json")
    assert reader.sha(d / "access.json") == read(d / "access_seal.json")["sha"]
    old_q = read(REPLAY / "7b/queries.json")
    (anchor_bank,) = [b for b, j in old_q.items() if "anchor" in j]
    jobs = {anchor_bank: {"anchor": old_q[anchor_bank]["anchor"]}}
    banks = {anchor_bank: (REPLAY / "7b/banks" / anchor_bank).resolve(strict=True)}
    links = d / "banks"
    links.mkdir()
    aliases, total = {}, 0
    for k in sorted({v["key"] for v in plans.values()}):
        bank = "stream_" + k
        p = links / bank
        p.symlink_to((MANIFEST / "tapes" / (k + ".tape")).resolve(strict=True))
        banks[bank] = p
        n, t, _ = replay_packets(p)
        for u in sorted(u for u, v in plans.items() if v["key"] == k):
            v = plans[u]
            seqs = {a: sorted(t[i] for i in v[a]) for a in "ESM"}
            known, views, alias = {}, {}, {}
            for a in "ESM":
                tag = known.setdefault(tuple(seqs[a]), a)
                alias[a] = tag
                if tag == a:
                    views[a] = seqs[a]
            aliases[u] = alias
            total += len(views)
            jobs.setdefault(bank, {})[u] = dict(prompt=rows[u]["prompt"], views=views)
    write(d / "aliases.json", aliases)
    print("views", total, flush=True)
    probe_prepare(d, jobs, banks, read(REPLAY / "7b/reference.json"))  # phase 1 lives in d/7b


if __name__ == "__main__":
    d = Path(sys.argv[2]).resolve()
    {"text": text, "plan": plan, "prepare1": prepare1}[sys.argv[1]](d)
