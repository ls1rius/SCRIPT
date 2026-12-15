"""Evaluate fixed query centering with the same keys and images as direct reading."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.encode_query_center import DESIGN, read, reader, source, write
from script.fit_slot_rank import banks, contrast, lv_banks, lv_labels
from script_core.query_center import rankings, shared_fraction, unit_keys

HASHES = {
    "lv": "4c30813aae373cae886e2743ee493f5d72ba8208b63159c140bd96f2013926cf",
    "nlq": "434965136becb84b072f12f0e99080e482b2175be688862c02aaafa1fd65eb45",
}
CUTS = (1, 4, 8, 16, 32)


def score(stream, mu, empty, old, labels, reference):
    chosen = {}
    rows = []
    for clip, us, x, ts, s in stream:
        assert s.shape == (len(us), 192) and x.shape == (192, 768)
        ranks = rankings(clip, x, s, mu, empty)
        ranks["hybrid"] = np.asarray([old[u]["ranks"]["hybrid"][:32] for u in us])
        # All questions in this clip supply donors, including those without spans.
        shared = {k: shared_fraction(r[:, :16], len(ts)) for k, r in ranks.items()}
        visual = unit_keys(x) @ unit_keys(x).T
        a, b = np.triu_indices(16, 1)
        for j, u in enumerate(us):
            assert (
                u not in chosen
                and old[u]["clip"] == clip
                and old[u]["times"] == ts.tolist()
            )
            assert ranks["raw"][j].tolist() == old[u]["ranks"]["raw"][:32]
            chosen[u] = {
                "clip": clip,
                "ranks": {k: z[j].tolist() for k, z in ranks.items()},
            }
            if u not in labels:
                continue
            g = labels[u]
            assert g["clip"] == clip
            pos = (ts >= g["lo"]) & (ts < g["hi"])
            metrics = {}
            ok = {}
            for k, indices in ranks.items():
                t = indices[j, :16]
                for cut in CUTS:
                    ok[k + str(cut)] = int(pos[indices[j, :cut]].any())
                ok[k] = ok[k + "16"]
                v = indices[:, :16]
                metrics[k] = {
                    "cos": float(visual[t[a], t[b]].mean()),
                    "adjacent": int(np.sum(np.diff(np.sort(t)) == 1)),
                }
                if len(us) > 1:
                    metrics[k].update(
                        shared=float(shared[k][j]),
                        donor=float((pos[v].any(axis=1).sum() - ok[k]) / (len(us) - 1)),
                    )
            for key in ("raw", "hybrid"):
                assert ok[key] == reference[u]["ok"][key]
            assert g["video"] == reference[u]["key"]
            rows.append(
                {
                    "uid": u,
                    "key": g["video"],
                    "ok": ok,
                    "stored": int(pos.sum()),
                    "metrics": metrics,
                }
            )
    assert set(chosen) == set(old) and {r["uid"] for r in rows} == set(reference)
    return rows, chosen


def summarize(rows):
    names = list(rows[0]["metrics"])
    tests = {m: contrast(rows, {"center": 1, m: -1}) for m in names if m != "center"}
    primary = tests["raw"]
    totals = {k: sum(r["ok"][k] for r in rows) for k in rows[0]["ok"]}
    means = {}
    eligible = [r for r in rows if "donor" in r["metrics"]["raw"]]
    for name in names:
        means[name] = {
            m: float(
                np.mean(
                    [
                        r["metrics"][name][m]
                        for r in (eligible if m in ("donor", "shared") else rows)
                    ]
                )
            )
            for m in ("cos", "adjacent", "shared", "donor")
        }
        means[name]["own_non_singleton"] = float(
            np.mean([r["ok"][name] for r in eligible])
        )
    sub = {}
    for i in range(3):
        group = [r for r in rows if min(2, r["stored"]) == i]
        d = [r["ok"]["center"] - r["ok"]["raw"] for r in group]
        sub[str(i)] = {"n": len(group), "gain": d.count(1), "loss": d.count(-1)}
    return {
        "passed": primary["ci_pp"][0] > 0 and primary["video_sign_flip_p"] < 0.05,
        "tests": tests,
        "totals": totals,
        "means": means,
        "multiple_queries": len(eligible),
        "by_stored": sub,
        "rows": rows,
    }


def run(root):
    cfg, _, splits = source(root)
    fit = read(root / "fit.json")
    assert fit["design"] == DESIGN and all(
        reader.sha(root / k) == s for k, s in fit["files"].items()
    )
    mu = np.load(root / "background.npy")
    empty = np.load(root / "empty.npy")
    assert np.array_equal(
        mu,
        np.load(root / "train_embeddings.npy")
        .mean(axis=0, dtype=np.float64)
        .astype(np.float32),
    )
    path = ROOT / cfg["baseline"]
    assert reader.sha(path) == cfg["baseline_sha"]
    prev = read(path)
    lv = ROOT / cfg["lv"]
    result = {}
    for name, stream, labels in [
        ("nlq", banks(ROOT / cfg["val"], False), {g["id"]: g for g in splits["val"]}),
        ("lv", lv_banks(lv), lv_labels(lv)),
    ]:
        before = path.parent / (name + "_readouts.json")
        assert reader.sha(before) == HASHES[name]
        reference = {r["uid"]: r for r in prev[name]["rows"]}
        rows, lists = score(stream, mu, empty, read(before), labels, reference)
        write(root / (name + "_readouts.json"), lists)
        result[name] = summarize(rows)
        print(name, result[name]["totals"], result[name]["tests"]["raw"], flush=True)
    assert [result[k]["totals"]["raw"] for k in ("nlq", "lv")] == [250, 428]
    write(
        root / "report.json",
        {
            "design": DESIGN,
            "at": reader.now(),
            "complete": True,
            "transfer": all(v["passed"] for v in result.values()),
            "qa": result["lv"]["passed"],
            **result,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
