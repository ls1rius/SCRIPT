"""Raw credit and within-question hit-vs-miss contrasts for the Mini arms."""

from pathlib import Path
import sys, itertools
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_diverse_qa import reader, read, write, ARMS
from script.report_mid_ties import inference
from script.audit_lv_answers import verify


def audit(root):
    assert (
        reader.sha(root / "verify-design.json")
        == "1b67c32ae741c37615947a3518dc34d48a52f6e11f98bb8321188634a192ab2a"
    )
    assert reader.sha(root / "design.json") == read(root / "verify-design.json")["sha"]
    cfg = read(root / "design.json")
    d = root / "7b"
    prior = ROOT / cfg["baseline"]
    old = prior / "7b"
    for p in [old, d]:
        assert read(p / "control/queue_status.json")["state"] == "complete"
        reader.clean.verify(p)
    rep = read(root / "report.json")
    assert rep["complete"]
    src = ROOT / read(prior / "design.json")["source"]
    eq = ROOT / read(src / "design.json")["eq"]
    gold = {r["uid"]: r["gold"] for r in read(eq / "7b_report.json")["rows"]}
    loc = {
        r["uid"]: r for r in read(ROOT / cfg["localization"] / "report.json")["rows"]
    }
    candidates = read(d / "candidates.json")
    jobs, base = [read(x / "queries.json") for x in [d, old]]
    rows = []
    for u, c in candidates.items():
        key = "mini_" + c["key"]
        views = {"D": base[key][u]["views"]["D"]}
        outputs = {"D": read(old / "shards/s0" / (u + ".json"))["D"]}
        if u in jobs.get(key, {}):
            assert (d / "banks" / key).resolve() == (old / "banks" / key).resolve()
            assert jobs[key][u]["prompt"] == base[key][u]["prompt"]
            views.update(jobs[key][u]["views"])
            outputs.update(read(d / "shards/s0" / (u + ".json")))
        scores = {}
        for a, b in c["aliases"].items():
            v = outputs[b]
            assert v["presentation"] == views[b] and v["image_tokens"] == 1344
            if u in loc:
                assert views[b] == sorted(loc[u]["times"][a])
            x = v["original"]
            scores[a] = sum(
                max(p, key=lambda j: x[j]) == gold[u]
                for p in itertools.permutations(range(4))
            )
        rows.append(dict(uid=u, key=c["key"], scores=scores))
    assert len(rows) == 1096
    for a in ARMS:
        assert abs(sum(r["scores"][a] for r in rows) / 24 - rep["totals"][a]) < 1e-9
    stats = {}
    for name in rep["tests"]:
        a, b = name
        diff = np.array([r["scores"][a] - r["scores"][b] for r in rows])
        verify([r["key"] for r in rows], diff, 24, rep["tests"][name]["mean_rule"])
        mask = np.array(
            [
                loc[r["uid"]][a] - loc[r["uid"]][b] if r["uid"] in loc else 0
                for r in rows
            ]
        )
        keys = [r["key"] for r, z in zip(rows, mask) if z]
        z = (diff * mask)[mask != 0]
        test = inference(keys, z)
        verify(keys, z, 1, test)
        stats[name] = dict(
            gain=float(diff.clip(min=0).sum() / 24),
            loss=float(-diff.clip(max=0).sum() / 24),
            n=len(keys),
            hit_net=float(z.sum() / 24),
            ci=[v / 24 for v in test["ci"]],
            p=test["p"],
            unchanged_hit_net=float(diff[mask == 0].sum() / 24),
        )
    write(
        root / "verified.json",
        dict(report=reader.sha(root / "report.json"), stats=stats, rows=rows),
    )
    print(stats)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
