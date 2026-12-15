"""Video-MME validation, after phase 1. See workdirs/stream-videomme-replay-20261214-r1/design.json.

  prepare2  read phase-1 S margins and the development choice; if it is not M, prepare the BL view
            on B-triggered questions in <dir>/phase2 (its own 7b reader).
  report    after every reader closed: E, S, M, G, B, P, BL, Holm over H1 (G-S) and H2 (B-S).
"""

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plan_holdout_replay import REPLAY, split, stored
from script.plan_gap_locate import views as gap_views, zscores
from script.plan_videomme_replay import MANIFEST
from script.report_holdout_replay import one_sided_flip, subset_sums
from script.report_stream_probe import guard, stats, predict
from script.run_stream_probe import prepare as probe_prepare, read, write, reader, replay_packets

TAU = 1.625
LOCATE = ROOT / "workdirs/stream-gap-locate-20261214-r1"


def margin(item):
    x = np.sort(np.array(item["original"], float))[::-1]
    return float(x[0] - x[1])


def phase1(d):
    f = guard(d / "7b")
    al = read(d / "aliases.json")
    out = {}
    for u in read(d / "access.json"):
        r = read(f / (u + ".json"))
        out[u] = {a: r[al[u][a]] for a in "ESM"}
    return out


def gate(plans, reads):
    return {u: bool(plans[u]["witnesses"]) and margin(reads[u]["S"]) < TAU for u in plans}


def prepare2(d):
    choice = read(LOCATE / "report.json")["selection"]["chosen"]
    plans = read(d / "access.json")
    assert reader.sha(d / "access.json") == read(d / "access_seal.json")["sha"]
    reads = phase1(d)
    trig = gate(plans, reads)
    write(d / "phase2_choice.json", dict(chosen=choice, triggers=sum(trig.values())))
    print("chosen", choice, "triggers", sum(trig.values()), flush=True)
    if choice == "M":
        return
    rows = read(d / "questions.json")
    with np.load(d / "text.npz") as z:
        vectors = dict(zip(z["texts"].tolist(), z["features"].astype(float)))
    p2 = d / "phase2"
    p2.mkdir()
    shutil.copyfile(d / "design.json", p2 / "design.json")
    old_q = read(REPLAY / "7b/queries.json")
    (anchor_bank,) = [b for b, j in old_q.items() if "anchor" in j]
    jobs = {anchor_bank: {"anchor": old_q[anchor_bank]["anchor"]}}
    banks = {anchor_bank: (REPLAY / "7b/banks" / anchor_bank).resolve(strict=True)}
    views_out = {}
    for k in sorted({plans[u]["key"] for u in plans if trig[u]}):
        with np.load(MANIFEST / "keys" / (k + ".npz")) as z:
            keys = z["keys"]
        bank = "stream_" + k
        banks[bank] = (d / "banks" / bank).resolve(strict=True)
        n, t, _ = replay_packets(d / "banks" / bank)
        for u in sorted(u for u in plans if trig[u] and plans[u]["key"] == k):
            parts = split(rows[u]["prompt"])
            opts = [x.strip() for x in parts[1:]]
            order = sorted(opts)
            col = [order.index(o) for o in opts]
            text = np.stack([vectors[x] for x in [parts[0].strip()] + order])
            sc = np.array(reads[u]["S"]["original"], float)
            letters = np.argsort(-sc, kind="stable")
            comp, rest = [int(i) for i in letters[:2]], [int(i) for i in letters[2:]]
            v = gap_views(zscores(keys, text), [col[i] for i in comp], [col[i] for i in rest],
                          col[int(letters[0])], col[int(letters[1])], plans[u]["S"])[choice]
            views_out[u] = v
            jobs.setdefault(bank, {})[u] = dict(prompt=rows[u]["prompt"], views=dict(L=sorted(t[i] for i in v)))
    write(d / "phase2_views.json", views_out)
    probe_prepare(p2, jobs, banks, read(REPLAY / "7b/reference.json"))
    print("phase2 views", len(views_out), flush=True)


def test_rule(keys, x, i, j, flags):
    karr, farr = np.array(keys), np.array(flags)
    z = [int((x[karr == k, i] - x[karr == k, j]).sum()) for k in sorted(set(keys))]
    gain = (x[:, 2] - x[:, 1]).sum(1).astype(int)  # M minus S
    actual = int(gain[farr].sum())
    dist = Counter({0: 1})
    for k in sorted(set(keys)):
        ix = karr == k
        local = subset_sums(gain[ix].tolist(), int(farr[ix].sum()))
        nxt = Counter()
        for a, w in local.items():
            for s, c in dist.items():
                nxt[a + s] += w * c
        dist = nxt
    tot = sum(dist.values())
    return dict(flip_p=one_sided_flip(z), random_p=sum(c for s, c in dist.items() if s >= actual) / tot,
                random_expected=sum(s * c for s, c in dist.items()) / tot / 24)


def report(d):
    rows = read(d / "questions.json")
    plans = read(d / "access.json")
    reads = phase1(d)
    trig = gate(plans, reads)
    choice = read(d / "phase2_choice.json")["chosen"]
    f2 = guard(d / "phase2/7b") if choice != "M" else None
    gold = {}
    for line in (MANIFEST / "test.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["question_id"] in rows:
            gold[r["question_id"]] = "ABCD".index(r["answer"])
    names = ["E", "S", "M", "G", "B", "P", "BL"]
    keys, ok, out = [], [], []
    for u in sorted(rows):
        v, it, g = plans[u], reads[u], gold[u]
        s, m = it["S"], it["M"]
        b = trig[u]
        L = read(f2 / (u + ".json"))["L"] if (f2 and b) else m
        arms = dict(E=it["E"], S=s, M=m, G=m if v["trigger"] else s, B=m if b else s,
                    P=s if margin(s) >= margin(m) else m, BL=L if b else s)
        o = {a: (predict(x, g) == g).astype(int) for a, x in arms.items()}
        keys.append(v["key"])
        ok.append(np.stack([o[a] for a in names]))
        out.append(dict(uid=u, key=v["key"], task=rows[u]["task"], cue=v["trigger"], gate=b,
                        margin_S=margin(s), correct={a: float(x.mean()) for a, x in o.items()}))
    x = np.stack(ok)
    ix = {a: i for i, a in enumerate(names)}
    totals = {a: float(x[:, i].sum() / 24) for i, a in enumerate(names)}
    tests = {}
    for a, b in [("G", "S"), ("B", "S"), ("G", "M"), ("B", "M"), ("B", "P"), ("B", "G"), ("M", "S"), ("S", "E"), ("BL", "B")]:
        delta = x[:, ix[a]] - x[:, ix[b]]
        t = stats(keys, delta)
        t.update(gain=float((delta > 0).sum() / 24), loss=float((delta < 0).sum() / 24))
        tests[a + "-" + b] = t
    h1 = test_rule(keys, x, ix["G"], ix["S"], [r["cue"] for r in out])
    h2 = test_rule(keys, x, ix["B"], ix["S"], [r["gate"] for r in out])
    ps = sorted([("H1", h1["flip_p"]), ("H2", h2["flip_p"])], key=lambda z: z[1])
    holm = {ps[0][0]: min(1, 2 * ps[0][1])}
    holm[ps[1][0]] = max(holm[ps[0][0]], min(1, ps[1][1]))
    for h, r, name in [("H1", h1, "G-S"), ("H2", h2, "B-S")]:
        r["holm_p"] = holm[h]
        r["net"] = tests[name]["net"]
        r["passed"] = bool(r["net"] > 0 and r["holm_p"] < .05 and r["random_p"] < .05)
    tasks = {}
    for t_ in sorted({r["task"] for r in out}):
        sel = [r for r in out if r["task"] == t_]
        tasks[t_] = dict(n=len(sel), **{a: sum(r["correct"][a] for r in sel) for a in names})
    result = dict(complete=True, questions=len(out), videos=len(set(keys)), totals=totals, H1=h1, H2=h2,
                  chosen_localization=choice, cue_triggers=sum(r["cue"] for r in out),
                  gate_triggers=sum(r["gate"] for r in out),
                  reader_calls=dict(S=len(out), G=len(out), B=len(out) + sum(r["gate"] for r in out), P=2 * len(out)),
                  tests=tests, by_task=tasks)
    print(json.dumps({k: v for k, v in result.items() if k not in ("tests", "by_task")}, indent=1))
    write(d / "report.json", dict(result, rows=out))


if __name__ == "__main__":
    d = Path(sys.argv[2]).resolve()
    {"prepare2": prepare2, "report": report}[sys.argv[1]](d)
