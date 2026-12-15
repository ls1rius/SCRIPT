"""Development-only packed key study. Compare against the exact same CPU queries."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_capacity_curve import read, reader, write
from script_core.key_codec import pack, unpack
from script_core.sealed_index import Index


def evaluate(banks, texts):
    detail = {}
    for bits in (4, 6, 8):
        for mode in ("max", "sqrt", "block", "mix"):
            sets = []
            for k, x in banks.items():
                code = pack(x, bits, mode)
                approx = unpack(code, bits, mode)
                ref = x / np.linalg.norm(x, axis=1, keepdims=True)
                baseline = texts[k] @ ref.T
                test = texts[k] @ approx.T
                a, b = [np.argsort(-z, kind="stable")[:, :16] for z in (baseline, test)]
                common = [len(set(i) & set(j)) for i, j in zip(a, b, strict=True)]
                sets.append(
                    {
                        "key": k,
                        "n": len(common),
                        "common": sum(common),
                        "same": common.count(16),
                        "abs_delta": float(np.abs(test - baseline).sum()),
                        "max_delta": float(np.abs(test - baseline).max()),
                    }
                )
            n = sum(c["n"] for c in sets)
            detail[f"{mode}{bits}"] = {
                "bytes": code.shape[1],
                "n": n,
                "mean_overlap": sum(c["common"] for c in sets) / n,
                "identical": sum(c["same"] for c in sets),
                "mae": sum(c["abs_delta"] for c in sets) / (n * 192),
                "worst": max(c["max_delta"] for c in sets),
                "per_video": sets,
            }
    return detail


def dev(prior):
    meta = read(prior / "prior.json")
    assert reader.sha(prior / "features.npy") == meta["feature_sha"]
    x = np.load(prior / "features.npy")
    src = Path(meta["source"]) / "dev"
    index = Path(meta["index"])
    reader.clean.verify(src)
    builds = read(index / "shards/s0/builds.json")
    banks = {}
    texts = {}
    for key, qs in read(src / "cases.json").items():
        f = index / "index" / (key + ".idx")
        assert reader.sha(f) == builds[key]["sha"]
        with f.open("rb") as handle:
            banks[key] = Index(handle).keys().astype(np.float32)
        texts[key] = x[[meta["ids"].index(uid) for uid in qs]]
    assert len(banks) == 20 and sum(map(len, texts.values())) == 275
    return evaluate(banks, texts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prior", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    metrics = dev(a.prior)
    write(a.out, {"at": reader.now(), "metrics": metrics})
    for k, v in metrics.items():
        print(
            k,
            v["bytes"],
            round(v["mean_overlap"], 3),
            v["identical"],
            round(v["mae"], 6),
        )
