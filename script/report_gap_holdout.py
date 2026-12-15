"""Pre-registered evidence-gap gate on the held-out reads. Run only after the held-out report closed."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_holdout_replay import one_sided_flip, subset_sums
from script.report_stream_probe import guard, stats, predict, read, write, reader
from script.plan_holdout_replay import held_out, LV

TAU = 1.625
SRC = ROOT / "workdirs/stream-holdout-replay-20261214-r1"


def margin(item):
    x = np.sort(np.array(item["original"], float))[::-1]
    return float(x[0] - x[1])


def main(d):
    assert read(SRC / "report.json")["complete"]
    f = guard(SRC / "7b")
    rows = held_out()
    plans = read(SRC / "access.json")
    assert reader.sha(SRC / "access.json") == read(SRC / "access_seal.json")["sha"]
    aliases = read(SRC / "aliases.json")
    gold = {}
    for line in LV.read_text().splitlines():
        for q in json.loads(line)["qa"]:
            if q["uid"] in rows:
                gold[q["uid"]] = "ABCD".index(q["answer"])
    keys, ok, flags, out = [], [], [], []
    calls = Counter()
    for u in sorted(rows, key=int):
        v, r, al = plans[u], read(f / (u + ".json")), aliases[u]
        s, m = r[al["S"]], r[al["M"]]
        conf = margin(s) >= TAU
        witness = bool(v["witnesses"])
        b = witness and not conf
        pick = s if margin(s) >= margin(m) else m
        arms = dict(S=s, M=m, G=m if v["trigger"] else s, B=m if b else s, P=pick)
        o = {a: (predict(x, gold[u]) == gold[u]).astype(int) for a, x in arms.items()}
        keys.append(v["key"])
        flags.append(b)
        ok.append(np.stack([o[a] for a in "SMGBP"]))
        calls["B"] += 1 + b
        reason = "confident" if conf else ("replayed" if witness else "no_new_evidence")
        out.append(dict(uid=u, key=v["key"], margin_S=margin(s), witness=witness, cue=v["trigger"],
                        replay=b, stop=reason, correct={a: float(x.mean()) for a, x in o.items()}))
    x = np.stack(ok)
    assert x.shape == (245, 5, 24)
    names = "SMGBP"
    totals = {a: float(x[:, i].sum() / 24) for i, a in enumerate(names)}
    tests = {}
    for name, i, j in [("BS", 3, 0), ("BG", 3, 2), ("BM", 3, 1), ("BP", 3, 4), ("GS", 2, 0)]:
        delta = x[:, i] - x[:, j]
        t = stats(keys, delta)
        t.update(gain=float((delta > 0).sum() / 24), loss=float((delta < 0).sum() / 24))
        tests[name] = t
    karr, farr = np.array(keys), np.array(flags)
    z = [int((x[karr == k, 3] - x[karr == k, 0]).sum()) for k in sorted(set(keys))]
    gain = (x[:, 1] - x[:, 0]).sum(1).astype(int)
    actual = int(gain[farr].sum())
    dist = Counter({0: 1})
    for k in sorted(set(keys)):
        ix = karr == k
        local = subset_sums(gain[ix].tolist(), int(farr[ix].sum()))
        nxt = Counter()
        for i, a in local.items():
            for s_, w in dist.items():
                nxt[i + s_] += w * a
        dist = nxt
    total = sum(dist.values())
    p_random = sum(w for s_, w in dist.items() if s_ >= actual) / total
    conf = np.array([r["stop"] == "confident" for r in out])
    wit = np.array([r["witness"] for r in out])
    S_, M_ = x[:, 0].mean(1), x[:, 1].mean(1)
    result = dict(
        complete=True, tau=TAU, totals=totals, tests=tests,
        replays=int(farr.sum()), reader_calls=dict(S=245, M=245, G=245, B=calls["B"], P=490),
        stops=dict(Counter(r["stop"] for r in out)),
        primary=dict(net=tests["BS"]["net"], one_sided_flip_p=one_sided_flip(z),
                     random_one_sided_p=p_random,
                     random_expected_net=sum(s_ * w for s_, w in dist.items()) / total / 24),
        decomposition=dict(
            confident=dict(n=int(conf.sum()), S=float(S_[conf].sum()), M=float(M_[conf].sum())),
            unsure_witness=dict(n=int((~conf & wit).sum()), S=float(S_[~conf & wit].sum()), M=float(M_[~conf & wit].sum())),
            unsure_no_witness=dict(n=int((~conf & ~wit).sum()), S=float(S_[~conf & ~wit].sum()), M=float(M_[~conf & ~wit].sum())),
        ),
    )
    p = result["primary"]
    p["passed"] = bool(p["net"] > 0 and p["one_sided_flip_p"] < 0.05 and p["random_one_sided_p"] < 0.05)
    print(json.dumps({k: v for k, v in result.items() if k != "tests"}, indent=1))
    write(d / "report.json", dict(result, rows=out))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
