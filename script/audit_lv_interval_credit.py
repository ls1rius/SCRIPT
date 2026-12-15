"""Match same-question 16-image presentations by target coverage before scoring."""

from pathlib import Path
from itertools import permutations
import json, hashlib, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_lv_answers import read, verify
from script.report_mid_ties import inference


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, d):
    if p.exists():
        assert read(p) == d
    else:
        with p.open("x") as f:
            json.dump(d, f, indent=2)


def load(name, arms):
    d = ROOT / f"workdirs/online-{name}-qa-20261214-r1/7b"
    jobs = read(d / "queries.json")
    candidates = read(d / "candidates.json")
    prefix = {
        "evicted": "index_",
        "lv-linked": "journal_",
        "lv-diverse": "mini_",
        "lv-protect": "wide_",
    }[name]
    mini = ROOT / "workdirs/online-lv-mini-qa-20261214-r1/7b"
    prior = read(mini / "queries.json") if name == "lv-diverse" else {}
    out = {}
    for u, c in candidates.items():
        k = c["key"]
        j = prefix + k
        q = jobs.get(j, {}).get(u)
        al = c.get("aliases", {a: a for a in arms})
        views = {}
        for a in arms:
            b = al[a]
            old = name == "lv-diverse" and b == "D"
            src = prior[j][u] if old else q
            if old and q:
                assert q["prompt"] == src["prompt"]
            seq = src["views"][b]
            assert len(seq) == 16 and sorted(set(seq)) == seq
            views[a] = (seq, b, mini if old else d)
        out[u] = (k, views)
    assert len(out) == 1096
    return d, out


def contrasts(x, y, iv, last):
    lo, hi = iv
    a, b = [[t for t in seq if lo <= t < hi] for seq in (x, y)]
    if a and not b:
        yield "first"
    if len(a) > len(b) > 0:
        yield "density"
    if len(a) == len(b):
        if len(a) >= 2 and a[-1] - a[0] >= b[-1] - b[0] + 1:
            yield "span"
        c, d = [
            sum(lo <= (t + last / 2) % (last + 1) < hi for t in seq) for seq in (x, y)
        ]
        if c and not d:
            yield "shift_first"
        if c > d > 0:
            yield "shift_density"


def choose(dataset, iv):
    best = {}
    for name, (_, rows) in dataset.items():
        end = {}
        for u, (k, v) in rows.items():
            end[k] = max(end.get(k, 0), max(s[-1] for s, _, _ in v.values()))
        for u, interval in iv.items():
            k, v = rows[u]
            uniq = {}
            for arm, (seq, _, _) in v.items():
                uniq.setdefault(tuple(seq), arm)
            for x, y in permutations(uniq, 2):
                a, b = uniq[x], uniq[y]
                tie = hashlib.sha256(json.dumps([u, name, a, b]).encode()).hexdigest()
                n = len(set(x) - set(y))
                for kind in contrasts(x, y, interval, end[k]):
                    r = (n, tie, name, k, a, b)
                    g = best.setdefault(kind, {})
                    if u not in g or r < g[u]:
                        g[u] = r
    return {t: {u: list(v) for u, v in g.items()} for t, g in best.items()}


def score(d, rows, gold):
    report = read(d.parent / "report.json")
    assert report["complete"] and report["design"] == sha(d.parent / "design.json")
    for src in {s for _, v in rows.values() for _, _, s in v.values()}:
        assert read(src / "control/queue_status.json")["state"] == "complete"
    out = {}
    for u, (_, v) in rows.items():
        raw = {s: read(s / "shards/s0" / (u + ".json")) for _, _, s in v.values()}
        out[u] = {}
        tokens = set()
        for a, (seq, b, s) in v.items():
            r = raw[s][b]
            assert r["presentation"] == seq and r["image_tokens"] == 1344
            tokens.add(r["tokens"])
            x = r["original"]
            assert len(x) == 4 and np.isfinite(x).all()
            out[u][a] = sum(
                max(p, key=x.__getitem__) == gold[u] for p in permutations(range(4))
            )
        assert len(tokens) == 1
    for a, t in report["totals"].items():
        assert sum(row[a] for row in out.values()) == round(24 * t)
    return out


def summarize(pairs, credits):
    if not pairs:
        return {}
    keys = []
    z = []
    for u, (n, _, name, k, a, b) in pairs.items():
        v = credits[name][u]
        keys.append(k)
        z.append(v[a] - v[b])
    if len(set(keys)) < 2:
        return dict(n=len(z), net=sum(z) / 24)
    t = inference(keys, np.array(z))
    verify(keys, z, 1, t)
    return dict(
        n=len(z),
        videos=len(set(keys)),
        gain=sum(max(0, x) for x in z) / 24,
        loss=sum(max(0, -x) for x in z) / 24,
        net=sum(z) / 24,
        ci=[x / 24 for x in t["ci"]],
        p=t["p"],
    )


def run(root, mode):
    arms = read(root / "design.json")["arms"]
    labels = ROOT / "workdirs/online-cell-capacity-20261213-r1/locations.json"
    assert (
        sha(labels)
        == "d227ab1da88c41138ccbd75bba82d706e84bab879f145f996f51fb1a95bd068d"
    )
    iv = {
        r["uid"]: r["interval"]
        for r in read(labels)["rows"]
        if not r["clock"] and r["interval"]
    }
    assert len(iv) == 1089
    data = {name: load(name, a) for name, a in arms.items()}
    sets = {name: choose({name: d}, iv) for name, d in data.items()}
    hist = {k: v for k, v in data.items() if k != "lv-protect"}
    sets["history"] = choose(hist, iv)
    sets["pooled"] = choose(data, iv)
    path = root / "selection.json"
    if mode != "prepare":
        assert path.exists()
    save(path, dict(design=sha(root / "design.json"), pairs=sets))
    if mode == "prepare":
        for k, g in sets.items():
            print(k, {t: len(z) for t, z in g.items()})
        return
    assert mode in ("history", "full")
    truth = ROOT / "workdirs/online-equal-scale-20261213-r1/7b_report.json"
    assert (
        sha(truth) == "f1eb80fee7ddbda5182d3ab600b576c3c0b8828f68ad6abd3268838582ef14c9"
    )
    gold = {r["uid"]: r["gold"] for r in read(truth)["rows"]}
    active = hist if mode == "history" else data
    credits = {name: score(d, rows, gold) for name, (d, rows) in active.items()}
    stats = {}
    for k, g in sets.items():
        if mode == "history" and k in ("pooled", "lv-protect"):
            continue
        stats[k] = {
            t: dict(
                all=summarize(z, credits),
                one=summarize({u: v for u, v in z.items() if v[0] == 1}, credits),
            )
            for t, z in g.items()
        }
        print(k, {t: (r["all"]["n"], r["all"]["net"]) for t, r in stats[k].items()})
    save(
        root / (mode + ".json"), dict(selection=sha(path), stats=stats, credits=credits)
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
