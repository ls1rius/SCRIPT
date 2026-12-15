"""Score the held-out replication only after every reader shard closed."""

import json
import re
import sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_stream_probe import guard, stats, predict, read, write, reader
from script.plan_holdout_replay import held_out, LV


def one_sided_flip(z):
    dist = Counter({0: 1})
    for v in z:
        nxt = Counter()
        for s, w in dist.items():
            nxt[s + v] += w
            nxt[s - v] += w
        dist = nxt
    obs = sum(z)
    return sum(w for s, w in dist.items() if s >= obs) / sum(dist.values())


def subset_sums(values, n):
    dp = [Counter() for _ in range(n + 1)]
    dp[0][0] = 1
    for i, value in enumerate(values):
        for k in range(min(i + 1, n), 0, -1):
            for s, w in dp[k - 1].items():
                dp[k][s + value] += w
    assert dp[n].total() == comb(len(values), n)
    return dp[n]


def clock(s):
    parts = [int(x) for x in s.split(":")]
    v = 0
    for x in parts:
        v = v * 60 + x
    return v


def main(d):
    f = guard(d / "7b")
    anchor = read(f / "anchor.json")
    rows = held_out()
    plans = read(d / "access.json")
    assert reader.sha(d / "access.json") == read(d / "access_seal.json")["sha"]
    aliases = read(d / "aliases.json")
    gold, interval = {}, {}
    for line in LV.read_text().splitlines():
        x = json.loads(line)
        for q in x["qa"]:
            if q["uid"] in rows:
                gold[q["uid"]] = "ABCD".index(q["answer"])
                m = re.fullmatch(r"\s*([\d:]+)\s*-\s*([\d:]+)\s*", q.get("time_reference") or "")
                if m:
                    interval[q["uid"]] = (clock(m[1]), clock(m[2]))
    keys, ok, flags, out_rows, hits = [], [], [], [], defaultdict(int)
    reads = dict(fixed=0, replay=0, extra=0)
    for u in sorted(rows, key=int):
        v, r = plans[u], read(f / (u + ".json"))
        al = aliases[u]
        item = {a: r[al[a]] for a in al}
        tokens = {x["tokens"] for x in item.values()}
        assert len(tokens) == 1
        g = v["trigger"]
        arms = dict(E=item["E"], S=item["S"], M=item["M"], G=item["M"] if g else item["S"])
        o = {a: (predict(x, gold[u]) == gold[u]).astype(int) for a, x in arms.items()}
        if g:
            o["D"] = (predict(item["D"], gold[u]) == gold[u]).astype(int)
        keys.append(v["key"])
        flags.append(g)
        ok.append(np.stack([o[a] for a in "ESMG"]))
        reads["replay" if g else "fixed"] += 16
        reads["extra"] += v["extra"] if g else 0
        row = dict(uid=u, key=v["key"], trigger=g, extra=v["extra"],
                   correct={a: float(x.mean()) for a, x in o.items()},
                   witnesses=v["witnesses"])
        if u in interval:
            lo, hi = interval[u]
            ts = {a: arms[a]["presentation"] for a in arms}
            row["hit"] = {a: int(any(lo <= t < hi + 1 for t in s)) for a, s in ts.items()}
            for a, h in row["hit"].items():
                hits[a] += h
        out_rows.append(row)
    b = np.stack(ok)
    assert b.shape == (245, 4, 24)
    names = "ESMG"
    totals = {a: float(b[:, i].sum() / 24) for i, a in enumerate(names)}
    tests = {}
    for name, i, j in [("GS", 3, 1), ("GM", 3, 2), ("MS", 2, 1), ("SE", 1, 0), ("GE", 3, 0)]:
        delta = b[:, i] - b[:, j]
        t = stats(keys, delta)
        t.update(gain=float((delta > 0).sum() / 24), loss=float((delta < 0).sum() / 24))
        tests[name] = t
    karr = np.array(keys)
    z = [int((b[karr == k, 3] - b[karr == k, 1]).sum()) for k in sorted(set(keys))]
    p_flip = one_sided_flip(z)
    gain = (b[:, 2] - b[:, 1]).sum(1).astype(int)
    actual = int(gain[np.array(flags)].sum())
    dist = Counter({0: 1})
    for k in sorted(set(keys)):
        ix = karr == k
        n = int(np.array(flags)[ix].sum())
        local = subset_sums(gain[ix].tolist(), n)
        nxt = Counter()
        for i, a in local.items():
            for s, w in dist.items():
                nxt[i + s] += w * a
        dist = nxt
    total = sum(dist.values())
    p_random = sum(w for s, w in dist.items() if s >= actual) / total
    expected = sum(s * w for s, w in dist.items()) / total / 24
    trig = [r for r in out_rows if r["trigger"]]
    dm = dict(n=len(trig), D=sum(r["correct"]["D"] for r in trig), M=sum(r["correct"]["M"] for r in trig))
    gs = tests["GS"]
    result = dict(
        complete=True,
        anchor_gate=read(f / "gate.json"),
        questions=245,
        videos=len(set(keys)),
        totals=totals,
        tests=tests,
        triggers=int(sum(flags)),
        trigger_rate=float(np.mean(flags)),
        reads=reads,
        primary=dict(
            net=gs["net"],
            one_sided_flip_p=p_flip,
            random_expected_net=expected,
            random_one_sided_p=p_random,
            replicated=bool(gs["net"] > 0 and p_flip < 0.05 and p_random < 0.05),
        ),
        noninferiority_GM=dict(margin_pp=-3.0, ci=tests["GM"]["ci"],
                               conclusion="non-inferior" if tests["GM"]["ci"][0] > -3.0 else "inconclusive"),
        localization_on_triggers=dm,
        interval_hits=dict(labeled=sum("hit" in r for r in out_rows), **hits),
    )
    print(json.dumps({k: v for k, v in result.items() if k != "tests"}, indent=1))
    write(d / "report.json", dict(result, rows=out_rows))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
