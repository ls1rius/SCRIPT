"""Gap-targeted localization views on the development trigger set (see design.json)."""

import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plan_holdout_replay import ALT, ACCESS, DENSE, REPLAY, plan_video, split
from script.run_stream_probe import prepare as probe_prepare, read, write, reader, replay_packets

TAU = 1.625
OPTION_ALL = ROOT / "workdirs/stream-option-all-20261214-r1"


def s_read(reuse, u):
    r = reuse[u]
    return r["M"] if "M" in r else read(OPTION_ALL / "7b/shards/s0" / (u + ".json"))["M"]


def zscores(keys, text):
    """route(): cosine of every arrival with [stem]+sorted options, z over arrivals."""
    k = np.asarray(keys, float)
    t = np.asarray(text, float)
    s = (k @ t.T) / np.linalg.norm(k, axis=1)[:, None] / np.linalg.norm(t, axis=1)
    return (s - s.mean(0)) / s.std(0).clip(1e-9)


def rank(x, limit=16):
    return np.argsort(-x, kind="stable")[:limit].tolist()


def views(z, cols_c, cols_x, a, b, s_order):
    q, opt = z[:, 0], z[:, 1:]
    C = rank(q + 0.5 * opt[:, cols_c].max(1))
    X = rank(q + 0.5 * opt[:, cols_x].max(1))
    ka = np.argsort(-(q + 0.5 * (opt[:, a] - opt[:, b])), kind="stable")
    kb = np.argsort(-(q + 0.5 * (opt[:, b] - opt[:, a])), kind="stable")
    K, ia, ib = [], 0, 0
    while len(K) < 16:
        src = ka if len(K) % 2 == 0 else kb
        i = ia if len(K) % 2 == 0 else ib
        while int(src[i]) in K:
            i += 1
        K.append(int(src[i]))
        if len(K) % 2 == 1:
            ia = i + 1
        else:
            ib = i + 1
    R = list(s_order[:8])
    for i in np.argsort(-(q + 0.5 * opt[:, cols_c].max(1)), kind="stable"):
        if len(R) == 16:
            break
        if int(i) not in R:
            R.append(int(i))
    return dict(C=C, K=K, X=X, R=R)


def plan(d):
    access = read(ACCESS / "access.json")
    reuse = read(OPTION_ALL / "reuse.json")
    jobs_text = read(ALT / "jobs.json")
    prompts = read(ROOT / read(ALT / "design.json")["qa"] / "queries.json")
    with np.load(ALT / "text.npz") as z:
        vectors = dict(zip(z["texts"].tolist(), z["features"].astype(float)))
    out, cpu = {}, 0.0
    for k in sorted({v["key"] for v in access.values()}):
        us = {u: prompts["journal_" + k][u]["prompt"] for u, v in access.items() if v["key"] == k}
        with np.load(DENSE / "gpu/shards/s0" / (k + ".npz")) as f:
            keys = f["keys"]
        base, ids, _ = plan_video(keys, vectors, us)
        stored = set(ids)
        for u, p in us.items():
            s = s_read(reuse, u)
            sc = np.array(s["original"], float)
            srt = np.sort(sc)[::-1]
            if not (srt[0] - srt[1] < TAU and access[u]["witnesses"]):
                continue
            assert base[u]["M"] == access[u]["M"] and base[u]["trigger"] == access[u]["trigger"]
            parts = split(p)
            opts = [x.strip() for x in parts[1:]]
            order = sorted(opts)
            col = [order.index(o) for o in opts]  # letter -> z column (0..3)
            tick = time.process_time()
            text = np.stack([vectors[t] for t in [parts[0].strip()] + order])
            z = zscores(keys, text)
            letters = np.argsort(-sc, kind="stable")
            comp = [int(i) for i in letters[:2]]
            rest = [int(i) for i in letters[2:]]
            v = views(z, [col[i] for i in comp], [col[i] for i in rest],
                      col[int(letters[0])], col[int(letters[1])], base[u]["S"])
            cpu += time.process_time() - tick
            out[u] = dict(key=k, competing=comp, mismatch=rest, M=access[u]["M"], S=base[u]["S"],
                          margin=float(srt[0] - srt[1]), witnesses=access[u]["witnesses"],
                          extra={a: len(set(x) - stored) for a, x in v.items()}, **v)
    print(len(out), flush=True)
    assert len(out) == 479
    write(d / "plans.json", out)
    write(d / "plans_seal.json", dict(sha=reader.sha(d / "plans.json"), cpu=cpu, questions=len(out)))


def prepare(d):
    plans = read(d / "plans.json")
    assert reader.sha(d / "plans.json") == read(d / "plans_seal.json")["sha"]
    prompts = read(ROOT / read(ALT / "design.json")["qa"] / "queries.json")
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
        p.symlink_to((DENSE / "gpu/tapes" / k).resolve(strict=True))
        banks[bank] = p
        n, t, _ = replay_packets(p)
        for u in sorted(u for u, v in plans.items() if v["key"] == k):
            v = plans[u]
            seqs = {a: sorted(t[i] for i in v[a]) for a in "MCKXR"}
            known = {tuple(seqs["M"]): "M"}
            views, alias = {}, {"M": "M"}
            for a in "CKXR":
                tag = known.setdefault(tuple(seqs[a]), a)
                alias[a] = tag
                if tag == a:
                    views[a] = seqs[a]
            aliases[u] = alias
            total += len(views)
            if views:
                jobs.setdefault(bank, {})[u] = dict(prompt=prompts["journal_" + k][u]["prompt"], views=views)
    write(d / "aliases.json", aliases)
    print("views", total, flush=True)
    probe_prepare(d, jobs, banks, read(REPLAY / "7b/reference.json"))


if __name__ == "__main__":
    d = Path(sys.argv[2]).resolve()
    {"plan": plan, "prepare": prepare}[sys.argv[1]](d)
