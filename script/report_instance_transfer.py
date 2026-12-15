"""Check direct template correlations, previous choices and video-held-out contrast."""

import sys, io
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_instance_transfer import (
    sources,
    read,
    write,
    reader,
    InstanceBank,
    DESIGN,
    spread,
    SLOTS,
)
from script.report_instance_mask import verify, inside
from script.audit_lv_answers import verify as check_stats
from script.report_mid_ties import inference


def report(rows):
    keys = [r["video"] for r in rows]
    y = {k: np.array([r["hits"][k] for r in rows]) for k in rows[0]["hits"]}
    tests = {}
    for m in ["time", "joint"]:
        i, o, f, x, z = [
            y[a + m] for a in ["inner0", "outer0", "full0", "inner1", "outer1"]
        ]
        for label, diff in [
            ("io", i - o),
            ("interaction", i - o - x + z),
            ("ifull", i - f),
            ("iref", i - x),
            ("iname", i - y["name" + m]),
        ]:
            v = inference(keys, diff)
            check_stats(keys, diff, 1, v)
            tests[label + m] = v
    return dict(
        n=len(rows),
        videos=len(set(keys)),
        totals={k: int(v.sum()) for k, v in y.items()},
        tests=tests,
    )


def run(root):
    old, src, cases, _ = sources(root)
    manifest = read(root / "manifest.json")
    assert len(manifest) == 182 and set(manifest) == set(cases)
    seen = {u for pair in read(old / "pairs.json")["pairs"] for u in pair}
    used = {cases[u]["video"] for u in seen}
    patch = {r["uid"]: r for r in read(src / "patch.json")["rows"]}
    f = src / "gpu/shards/s0"
    hashes = read(f / "states.json")
    rows = []
    counts = Counter()
    cpu = rss = 0
    for u, c in cases.items():
        p = root / "predictions" / (u + ".json")
        assert reader.sha(p) == manifest[u]
        r = read(p)
        assert r["uid"] == u and r["donor"] == "reflection"
        cpu += r["cpu"]
        rss = max(rss, r["peak_kib"])
        path = f / (c["clip"] + "_" + str(c["n"]) + ".bin")
        assert reader.sha(path) == hashes[path.name]
        s = InstanceBank(path.read_bytes())
        assert r["ids"] == spread(s.n, SLOTS)[-8:]
        images = []
        for i in r["ids"]:
            stamp, b = s.evidence(i)
            assert stamp == 1000 * i and 30 * i < c["limit"]
            images.append(np.asarray(Image.open(io.BytesIO(b)).convert("RGB")))
        counts["images"] += len(images)
        name = np.array(r["name"])
        best = lambda x: max(range(len(x)), key=lambda j: (x[j], j))
        norm = lambda x: (x - x.mean()) / max(1e-9, x.std())
        chosen = best(name)
        assert r["ids"][chosen] == patch[u]["choices"]["T"]["i"]
        scores = {}
        for j, template in enumerate(np.load(src / "exemplars" / (u + ".npy"))):
            for a, peaks in r["peaks"].items():
                seq = peaks[j]
                for frame, pt in zip(images, seq, strict=True):
                    if pt["box"] is None:
                        counts["invalid"] += 1
                    else:
                        verify(frame, template, pt, a)
                        counts["checked"] += 1
                rank = best(norm(name) + norm(np.array([v["score"] for v in seq])))
                assert rank == r["choices"][a][j]
                if a == "full":
                    prior = patch[u]["choices"]["PC"[j]]
                    counts["changed_time"] += int(r["ids"][rank] != prior["i"])
                    counts["changed_point"] += int(
                        seq[rank]["point"] != prior["center"]
                    )
                options = [(a + str(j), rank)]
                if a == "full" and not j:
                    options.append(("name", chosen))
                for k, idx in options:
                    hit = inside(c, r["ids"][idx], seq[idx]["point"])
                    scores[k + "time"] = int(hit is not None)
                    scores[k + "joint"] = hit or 0
        group = "swap" if u in seen else "shared" if c["video"] in used else "other"
        rows.append(dict(uid=u, video=c["video"], group=group, hits=scores))
    stats = {
        k: report([r for r in rows if k == "all" or r["group"] == k])
        for k in ["other", "swap", "shared", "all"]
    }
    assert stats["other"]["n"] == 33 and stats["other"]["videos"] == 18
    primary = stats["other"]["tests"]
    passed = all(
        primary[k]["ci"][0] > 0 and primary[k]["p"] < 0.05
        for k in ["iotime", "interactiontime"]
    )
    write(
        root / "report.json",
        dict(
            complete=True,
            design=DESIGN,
            manifest=reader.sha(root / "manifest.json"),
            passed=passed,
            cpu=cpu,
            worker_peak_kib=rss,
            counts=counts,
            stats=stats,
            rows=rows,
        ),
    )
    print(passed, cpu, rss, counts)
    for k, v in stats.items():
        print(
            k,
            v["totals"],
            [
                (t, v["tests"][t]["net"], v["tests"][t]["p"])
                for t in ["iotime", "interactiontime"]
            ],
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
