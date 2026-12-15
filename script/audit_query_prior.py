"""Estimate and subtract generic frame relevance, leave one video out."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_readout_gains import distance
from script.run_capacity_curve import read, reader, write
from script_core.capacity_curve import top16
from script_core.clock_query import target
from script_core.sealed_index import Index


def compare(out):
    meta = read(out / "prior.json")
    assert meta["feature_sha"] == reader.sha(out / "features.npy")
    x = np.load(out / "features.npy")
    src = Path(meta["source"]) / "dev"
    index = Path(meta["index"])
    reader.clean.verify(src)
    builds = read(index / "shards/s0/builds.json")
    labels = read(src / "evaluation.json")
    sources = read(src / "sources.json")
    rows = []
    clips = {}
    for key, qs in read(src / "cases.json").items():
        f = index / "index" / (key + ".idx")
        assert reader.sha(f) == builds[key]["sha"]
        with f.open("rb") as handle:
            bank = Index(handle)
            images = bank.keys().astype(float)
            times = [bank.record(i)[0] / 1000 for i in range(192)]
        images /= np.linalg.norm(images, axis=1, keepdims=True)
        own = np.array([uid in qs for uid in meta["ids"]])
        assert own.sum() == len(qs)
        stats = images @ x[~own].T
        prior = stats.mean(1)
        score_path = Path(sources[key]["retrieval"])
        assert reader.sha(score_path) == sources[key]["sha"]
        v = read(score_path)
        assert list(qs) == v["uids"] == [uid for uid in meta["ids"] if uid in qs]
        raw = np.array(v["scores"])
        clips[key] = {
            "prior_corr": float(np.corrcoef(prior, raw.mean(0))[0, 1]),
            "max_cpu_gpu_difference": float(abs(raw - x[own] @ images.T).max()),
        }
        for uid, scores in zip(v["uids"], raw, strict=True):
            variants = {
                "raw": scores,
                "half": scores - 0.5 * prior,
                "center": scores - prior,
                "more": scores - 1.5 * prior,
                "standard": (scores - prior) / stats.std(1),
                "other_same_video": scores - (raw.sum(0) - scores) / (len(raw) - 1),
            }
            ts = {name: top16(times, w, range(192)) for name, w in variants.items()}
            assert ts["raw"] == qs[uid]["selections"]["high16"]
            b = labels[uid]["bounds"]
            short = b and 1 <= b[1] - b[0] <= 60
            rows.append(
                {
                    "key": key,
                    "uid": uid,
                    "clock": target(qs[uid]["prompt"].split("(A)")[0].strip())
                    is not None,
                    "dist": {k: distance(t, b) for k, t in ts.items()} if short else {},
                    "times": ts,
                }
            )

    def summarize(group):
        result = {}
        for k in rows[0]["times"]:
            count = {key: [] for key in clips}
            for row in group:
                count[row["key"]].extend(row["times"][k])
            collisions = sum(
                sum(
                    m * (m - 1) // 2
                    for m in np.unique(a, return_counts=True)[1].tolist()
                )
                for a in count.values()
            )
            pairs = sum(
                (len(a) // 16) * (len(a) // 16 - 1) // 2 for a in count.values()
            )
            d = [row["dist"][k] for row in group if row["dist"]]
            result[k] = {
                "hits": [int(sum(x <= v for x in d)) for v in (0, 30, 90, 120)],
                "mean_common_frames_per_pair": round(collisions / pairs, 3),
            }
        return result

    data = {
        "all": summarize(rows),
        "no_clock": summarize([r for r in rows if not r["clock"]]),
        "videos": clips,
        "rows": rows,
    }
    write(out / "locations.json", data)
    print(
        data["all"],
        data["no_clock"],
        np.median([v["prior_corr"] for v in clips.values()]),
        max(v["max_cpu_gpu_difference"] for v in clips.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    compare(p.parse_args().out)
