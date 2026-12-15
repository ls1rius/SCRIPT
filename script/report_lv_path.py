"""Exact query-level QA decomposition after relevant runs close. Never read partial scores."""

import sys, itertools, math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_path import inputs, read, write, reader, DESIGN
from script.audit_lv_answers import verify
from script.report_mid_ties import inference

PRIORITY = np.argsort(list(itertools.permutations(range(4))), axis=1)
ASSIGN = "74597b7827e5f87fd3dc0dacb9c3ae3cf5ddf1add4f6ef701d5d5de8c2933f6c"


def guard(d):
    if read(d / "control/queue_status.json")["state"] != "complete":
        raise RuntimeError("no interim QA")
    report = read(d.parent / "report.json")
    assert report["complete"] and report["design"] == reader.sha(d / "design.json")
    assert read(d / "shards/s0/progress.json")["completed"] == 1097
    assert read(d / "shards/s0/gate.json")["delta"] <= 0.05
    return report


def predict(v, gold):
    x = np.array(v["original"])
    assert x.shape == (4,) and np.isfinite(x).all() and v["image_tokens"] == 1344
    top = x == max(x)
    pred = np.where(top, PRIORITY, 4).argmin(1)
    assert int(sum(pred == gold)) == (24 // int(sum(top)) if top[gold] else 0)
    return pred


def summarize(keys, x, y, gold):
    assert x.shape == y.shape == (len(keys), 24)
    pos = x == gold[:, None]
    neg = y == gold[:, None]
    diff = pos.astype(int) - neg
    totals = diff.sum(1)
    gain = int((diff > 0).sum())
    loss = int((diff < 0).sum())
    result = dict(
        n=len(keys),
        videos=len(set(keys)),
        first=float(pos.sum() / 24),
        second=float(neg.sum() / 24),
        flip=float((x != y).sum() / 24),
        gain=gain / 24,
        loss=loss / 24,
        net=(gain - loss) / 24,
        range=[int(diff.sum(0).min()), int(diff.sum(0).max())],
    )
    if len(set(keys)) > 1:
        g = math.gcd(24, *map(int, totals))
        vals = totals // g
        scale = 24 // g
        stat = inference(keys, vals)
        result.update(p=stat["p"], ci=(np.array(stat["ci"]) / scale).tolist())
        verify(keys, vals, scale, result)
    return result


def subsets(rows):
    groups = {"all": list(range(len(rows)))}
    for i, r in enumerate(rows):
        for name in ["storage", "hit", "distortion"]:
            groups.setdefault(name + "_" + r[name], []).append(i)
        groups.setdefault(r["storage"] + "_" + r["hit"], []).append(i)
        if "duration" in r:
            groups.setdefault("short" if r["duration"] <= 8 else "long", []).append(i)
        if r["hit"] in ["01", "10"]:
            groups.setdefault("discordant", []).append(i)
    return groups


def run(root, full):
    cfg, paths = inputs(root)
    assert reader.sha(root / "inputs.json") == ASSIGN
    rows = read(root / "inputs.json")["rows"]
    used = paths if full else paths[:1]
    reports = [guard(d) for d in used]
    aliases = [read(d / "candidates.json") for d in used]
    mini = read(paths[0] / "design.json")
    eq = ROOT / read(ROOT / mini["source"] / "design.json")["eq"]
    labels = {r["uid"]: r["gold"] for r in read(eq / "7b_report.json")["rows"]}
    names = "DFU" if full else "DF"
    gold = np.array([labels[r["uid"]] for r in rows])
    keys = np.array([r["key"] for r in rows])
    decisions = {a: [] for a in names}
    digests = {}
    for i, r in enumerate(rows):
        u = r["uid"]
        files = [d / "shards/s0" / (u + ".json") for d in used]
        digests[u] = [reader.sha(p) for p in files]
        answers = list(map(read, files))
        views = {
            a: answers[j][aliases[j][u]["aliases"][a]]
            for a in names
            for j in [int(a == "U")]
        }
        assert len({v["tokens"] for v in views.values()}) == 1
        for a, v in views.items():
            assert v["presentation"] == r["times"]["F" if a == "U" else a]
            decisions[a].append(predict(v, gold[i]))
    y = {k: np.stack(v) for k, v in decisions.items()}
    correct = {k: (v == gold[:, None]).astype(int) for k, v in y.items()}
    for k, v in correct.items():
        assert v.sum() / 24 == reports[int(k == "U")]["totals"][k]
    if full:
        np.testing.assert_array_equal(
            correct["D"] - correct["U"],
            correct["D"] - correct["F"] + correct["F"] - correct["U"],
        )
    groups = {}
    for name, idx in subsets(rows).items():
        results = {
            a + b: summarize(keys[idx], y[a][idx], y[b][idx], gold[idx])
            for a, b in itertools.combinations(names, 2)
        }
        if full:
            assert (
                abs(results["DU"]["net"] - results["DF"]["net"] - results["FU"]["net"])
                < 1e-10
            )
        groups[name] = results
    reference = reports[0]["tests"]["F"]["mean_rule"]
    for k in ["p", "net", "ci"]:
        np.testing.assert_allclose(groups["all"]["DF"][k], reference[k])
    idx = subsets(rows)["discordant"]
    hit = np.array([rows[i]["hit"] == "10" for i in idx])[:, None]
    first = np.where(hit, y["D"][idx], y["F"][idx])
    second = np.where(hit, y["F"][idx], y["D"][idx])
    aligned = summarize(keys[idx], first, second, gold[idx])
    for key in groups["all"]:
        for prefix in ["storage_", "hit_", "distortion_"]:
            assert (
                abs(
                    sum(
                        v[key]["net"] for k, v in groups.items() if k.startswith(prefix)
                    )
                    - groups["all"][key]["net"]
                )
                < 1e-9
            )
    output = "full.json" if full else "mini.json"
    write(
        root / output,
        dict(
            complete=True,
            design=DESIGN,
            inputs=ASSIGN,
            mode=names,
            at=reader.now(),
            groups=groups,
            hit_minus_miss=aligned,
            digests=digests,
        ),
    )
    print(groups["all"], aligned)


def check(old):
    d = old / "7b"
    result = guard(d)
    cfg = read(d / "design.json")
    eq = ROOT / read(ROOT / cfg["source"] / "design.json")["eq"]
    labels = {r["uid"]: r["gold"] for r in read(eq / "7b_report.json")["rows"]}
    c = read(d / "candidates.json")
    y = []
    for u in c:
        v = read(d / "shards/s0" / (u + ".json"))
        y.append([predict(v[a], labels[u]) for a in "NK"])
    x, z = np.stack(y).transpose(1, 0, 2)
    t = summarize(
        [r["key"] for r in c.values()], x, z, np.array([labels[u] for u in c])
    )
    for k in ["p", "net", "ci"]:
        np.testing.assert_allclose(t[k], result["tests"]["K"]["mean_rule"][k])
    print(t)


if __name__ == "__main__":
    path = Path(sys.argv[2])
    if sys.argv[1] == "check":
        check(path)
    elif sys.argv[1] in ["mini", "full"]:
        run(path, sys.argv[1] == "full")
