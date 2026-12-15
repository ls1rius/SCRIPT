"""Video-disjoint follow-up for packed keys. No interval or answer access."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_key_codec import Index, evaluate, read, reader, write

FROZEN = {
    "design.json": "054fa097781d49f7541e0a2ac2eec37532d9f920ae188ee0acbe1676b6111951",
    "script_core/key_codec.py": "97c5ce5078d20ba91cb32e8cb36ea4cf86300245b4962dca4da0297a060d01aa",
    "script/audit_key_codec.py": "7dec6afd13ff01e7aafc8ff93fa7aba0f661157c67ec8f58bd4d747099fb31c8",
}


def interval(left, right, threshold):
    data = []
    for x, y in zip(left["per_video"], right["per_video"], strict=True):
        assert x["key"] == y["key"] and x["n"] == y["n"]
        data.append([x["common"] - y["common"], x["n"]])
    a = np.array(data)
    draws = np.random.default_rng(1213).integers(len(a), size=(10000, len(a)))
    sums = a[draws].sum(1)
    ci = np.quantile(sums[:, 0] / sums[:, 1], [0.0125, 0.9875]).tolist()
    return {
        "n": int(a[:, 1].sum()),
        "videos": len(data),
        "mean": float(a[:, 0].sum() / a[:, 1].sum()),
        "ci": ci,
        "threshold": threshold,
        "supported": ci[0] > threshold,
    }


def encode(clip, queries):
    import torch
    from transformers import CLIPModel, CLIPProcessor

    net = CLIPModel.from_pretrained(
        clip, local_files_only=True, dtype=torch.float32
    ).eval()
    proc = CLIPProcessor.from_pretrained(clip, local_files_only=True, use_fast=False)
    parts = []
    with torch.inference_mode():
        for j in range(0, len(queries), 32):
            t = proc(
                text=queries[j : j + 32],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            )
            parts.append(
                torch.nn.functional.normalize(
                    net.get_text_features(**t).float()
                ).numpy()
            )
    return np.concatenate(parts)


def run(index, curve, out):
    for name, digest in FROZEN.items():
        assert reader.sha((out if name == "design.json" else ROOT) / name) == digest
    reader.clean.verify(index)
    meta = read(index / "protocol.json")
    builds = read(index / "shards/s0/builds.json")
    stems = read(index / "queries.json")
    keys = read(curve / "cohort.json")["test"]
    banks = {}
    queries = []
    ranges = {}
    for key, ids in keys.items():
        assert len(ids) == len(stems[key]) and set(ids) == set(stems[key])
        f = index / "index" / (key + ".idx")
        assert reader.sha(f) == builds[key]["sha"]
        with f.open("rb") as h:
            banks[key] = Index(h).keys().astype(np.float32)
        ranges[key] = (len(queries), len(queries) + len(ids))
        queries.extend(stems[key][uid] for uid in ids)
    assert len(banks) == 83 and len(queries) == 1274
    x = encode(meta["clip"], queries)
    assert x.shape == (1274, 768) and np.isfinite(x).all()
    np.save(out / "test_text.npy", x)
    write(out / "ranges.json", ranges)
    metrics = evaluate(banks, {k: x[a:b] for k, (a, b) in ranges.items()})
    tests = {
        k: interval(metrics[k], metrics["max8"], v)
        for k, v in [("mix6", -0.20), ("mix8", 0)]
    }
    write(
        out / "test.json",
        {
            "at": reader.now(),
            "design": FROZEN,
            "script_sha": reader.sha(Path(__file__)),
            "text_sha": reader.sha(out / "test_text.npy"),
            "primary": tests,
            "metrics": metrics,
        },
    )
    print(tests)
    for k, v in metrics.items():
        print(
            k,
            v["bytes"],
            round(v["mean_overlap"], 4),
            v["identical"],
            round(v["mae"], 6),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("index", "curve", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    run(a.index.resolve(), a.curve.resolve(), a.out.resolve())
