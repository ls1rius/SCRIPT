"""Check pooled first-hit association for sensitivity to stores and tie priorities."""

from pathlib import Path
import sys, itertools
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_lv_interval_credit import read, sha, load, verify, inference, save


def run(root):
    cfg = read(root / "design.json")
    report = read(root / "full.json")
    path = root / "selection.json"
    assert sha(path) == report["selection"]
    groups = read(path)["pairs"]
    selected = groups["pooled"]["first"]
    arms = cfg["arms"]
    data = {name: load(name, v)[1] for name, v in arms.items()}
    labels = ROOT / "workdirs/online-equal-scale-20261213-r1/7b_report.json"
    assert (
        sha(labels)
        == "f1eb80fee7ddbda5182d3ab600b576c3c0b8828f68ad6abd3268838582ef14c9"
    )
    gold = {r["uid"]: r["gold"] for r in read(labels)["rows"]}
    orders = np.array(list(itertools.permutations(range(4))))

    def contrast(u, row):
        _, _, name, key, a, b = row
        k, views = data[name][u]
        assert k == key

        def one(arm):
            times, alias, p = views[arm]
            r = read(p / "shards/s0" / (u + ".json"))[alias]
            assert times == r["presentation"]
            x = np.array(r["original"])
            pred = orders[np.arange(24), x[orders].argmax(1)]
            z = (pred == gold[u]).astype(int)
            assert z.sum() == report["credits"][name][u][arm]
            projected = np.where(x == x.max(), r["projected"], -np.inf)
            return np.r_[z, int(projected.argmax() == gold[u])]

        return one(a) - one(b)

    def stat(rows):
        keys = [r[3] for r in rows.values()]
        dz = np.stack([contrast(u, r) for u, r in rows.items()])
        z = dz[:, :24].sum(1)
        t = inference(keys, z)
        verify(keys, z, 1, t)
        by = dz.sum(0)
        return dict(
            n=len(z),
            net=t["net"] / 24,
            ci=[v / 24 for v in t["ci"]],
            p=t["p"],
            video_signs=[t["positive_videos"], t["negative_videos"]],
            drop_one_video_pp=[v / 24 for v in t["leave_one_range"]],
            priority_range=[int(by[:24].min()), int(by[:24].max())],
            projected=int(by[-1]),
            first=int(by[0]),
        )

    stats = {"all": stat(selected)}
    assert stats["all"]["net"] == report["stats"]["pooled"]["first"]["all"]["net"]
    for name in arms:
        stats[name] = stat({u: r for u, r in selected.items() if r[2] == name})
        alt = {}
        for other in arms:
            if other == name:
                continue
            for u, v in groups[other]["first"].items():
                if u not in alt or v < alt[u]:
                    alt[u] = v
        stats["omit_" + name] = stat(alt)
    for lo, hi in [(1, 1), (2, 4), (5, 16)]:
        stats[f"{lo}-{hi}"] = stat(
            {u: r for u, r in selected.items() if lo <= r[0] <= hi}
        )
    save(root / "sensitivity.json", dict(full=sha(root / "full.json"), stats=stats))
    for k, v in stats.items():
        print(
            k,
            v["n"],
            round(v["net"], 2),
            round(v["p"], 4),
            v["priority_range"],
            v["projected"],
            v["video_signs"],
            np.round(v["drop_one_video_pp"], 2),
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
