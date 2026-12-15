"""Full paired conditional replay. No labels during preparation."""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_stream_probe import (
    prepare,
    read,
    write,
    reader,
    packets,
    replay_packets,
)
from script.run_lv_expand_qa import data
from script_core.lv_expand import fit, ROOM, HEADER
from script.report_stream_probe import guard, gold_labels, predict, stats


def sources(d):
    c = read(d / "design.json")
    a, s = ROOT / c["access"], ROOT / c["sparse"]
    assert reader.sha(a / "access.json") == c["sha"] == read(a / "seal.json")["sha"]
    assert reader.sha(s / "reuse.json") == c["reuse"]
    return a, s, read(a / "access.json"), read(s / "reuse.json")


def build(d):
    a, s, plans, reuse = sources(d)
    cfg = read(a / "design.json")
    dense = ROOT / cfg["continuous"] / "gpu"
    sparse = ROOT / cfg["sparse"]
    old = ROOT / read(ROOT / cfg["text"] / "design.json")["qa"]
    reader.clean.verify(old)
    prompts = read(old / "queries.json")
    costs = read(a / "seal.json")["costs"]
    hashes = read(sparse / "sealed.json")["results"]
    jobs, banks, checks = {}, {}, {}
    ref = None
    tmp = d / "offsets"
    tmp.mkdir()
    for k, c in costs.items():
        us = [u for u, v in plans.items() if v["key"] == k]
        if not us:
            continue
        bank = "stream_" + k
        p = tmp / bank
        p.symlink_to((dense / "tapes" / k).resolve(strict=True))
        path = sparse / "states" / k
        assert reader.sha(p) == c["stream_sha"] and reader.sha(path) == hashes[k]["sha"]
        n, t, refs = replay_packets(p)
        with np.load(dense / "shards/s0" / (k + ".npz")) as z:
            assert n == c["n"] and np.array_equal(z["ts"], np.rint(np.array(t) * 1000))
        _, ts, stored = packets(path)
        bytime = dict(zip(t, refs))
        for time, r in zip(ts, stored):
            b = data(bytime[time])
            assert fit(HEADER.pack(round(time * 1000), len(b)) + b, ROOM)[8:] == data(r)
        checks[k] = len(ts)
        banks[bank] = p
        for u in us:
            v = plans[u]
            prompt = prompts["journal_" + k][u]["prompt"]
            x = reuse[u]["E"]
            assert (
                reuse[u]["key"] == k
                and sorted(t[i] for i in v["E"]) == x["presentation"]
            )
            if ref is None:
                jobs[bank] = {
                    "anchor": dict(prompt=prompt, views=dict(matched=x["presentation"]))
                }
                ref = dict(uid="anchor", times=x["presentation"], raw=x["raw"])
            seq = sorted(t[i] for i in v["M"])
            assert len(set(seq)) == 16
            jobs.setdefault(bank, {})[u] = dict(prompt=prompt, views=dict(M=seq))
    assert sum(map(len, jobs.values())) == 1097
    write(d / "checks.json", checks)
    prepare(d, jobs, banks, ref)


def report(d):
    a, s, plans, reuse = sources(d)
    f = guard(d / "7b")
    old = guard(s / "7b")
    labels = gold_labels(ROOT / read(s / "design.json")["baseline"])
    seq = {
        u: v["views"]["M"]
        for j in read(d / "7b/queries.json").values()
        for u, v in j.items()
        if u != "anchor"
    }
    keys = []
    scores = []
    flags = []
    rows = []
    for u, v in plans.items():
        r = reuse[u]
        x = r["E"]
        y = r["M"] if "M" in r else read(old / (u + ".json"))["M"]
        z = read(f / (u + ".json"))["M"]
        assert z["presentation"] == seq[u] and x["tokens"] == y["tokens"] == z["tokens"]
        g = v["trigger"]
        keys.append(v["key"])
        flags.append(g)
        ok = np.array(
            [
                predict(item, labels[u]) == labels[u]
                for item in (x, y, z, z if g else x)
            ],
            int,
        )
        scores.append(ok)
        rows.append(dict(uid=u, key=v["key"], trigger=g, correct=ok.mean(1).tolist()))
    b = np.stack(scores)
    assert len(b) == 1096 and np.allclose(b.sum((0, 2))[:2] / 24, [445.5, 468 + 1 / 3])
    tests = {}
    for name, i, j in [("GE", 3, 0), ("ME", 2, 0), ("MS", 2, 1)]:
        delta = b[:, i] - b[:, j]
        tests[name] = dict(
            stats(keys, delta),
            gain=float((delta > 0).sum() / 24),
            loss=float((delta < 0).sum() / 24),
        )
    rng = np.random.default_rng(20261214)
    null = np.zeros(50000, int)
    gain = (b[:, 2] - b[:, 0]).sum(1)
    expected = 0
    for k in sorted(set(keys)):
        ix = np.array(keys) == k
        n = int(np.sum(np.array(flags)[ix]))
        if n:
            x = gain[ix]
            expected += n * x.mean()
            pick = np.argpartition(rng.random((len(null), len(x))), n - 1, axis=1)[
                :, :n
            ]
            null += x[pick].sum(1)
    actual = gain[flags].sum()
    assert actual == (b[:, 3] - b[:, 0]).sum()
    result = dict(
        complete=True,
        arms=["E", "sparse_M", "dense_M", "G"],
        totals=(b.sum((0, 2)) / 24).tolist(),
        tests=tests,
        triggers=sum(flags),
        extra=sum(v["extra"] for v in plans.values() if v["trigger"]),
        random_net=expected / 24,
        p_random=float((1 + (null >= actual).sum()) / (len(null) + 1)),
    )
    print(result)
    write(d / "report.json", dict(result, rows=rows))


if __name__ == "__main__":
    {"prepare": build, "report": report}[sys.argv[2]](Path(sys.argv[1]))
