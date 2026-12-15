"""CPU only. Estimate a query prior using just the 275 development stems."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_capacity_curve import read, reader, write


def make(development, index, out):
    import torch
    from transformers import CLIPModel, CLIPProcessor

    reader.clean.verify(index)
    reader.clean.verify(development / "dev")
    p = read(index / "protocol.json")
    queries = read(index / "queries.json")
    ids = []
    stems = []
    for key, qs in read(development / "dev/cases.json").items():
        for uid, q in qs.items():
            stem = q["prompt"].split("(A)")[0].strip()
            assert queries[key][uid] == stem
            ids.append(uid)
            stems.append(stem)
    assert len(set(ids)) == len(ids) == 275
    net = CLIPModel.from_pretrained(
        p["clip"], local_files_only=True, torch_dtype=torch.float32
    ).eval()
    proc = CLIPProcessor.from_pretrained(
        p["clip"], local_files_only=True, use_fast=False
    )
    with torch.inference_mode():
        features = []
        for start in range(0, len(ids), 32):
            t = proc(
                text=stems[start : start + 32],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            )
            features.append(
                torch.nn.functional.normalize(
                    net.get_text_features(**t).float()
                ).numpy()
            )
    x = np.concatenate(features)
    assert x.shape == (275, 768) and np.isfinite(x).all()
    np.save(out / "features.npy", x)
    write(
        out / "prior.json",
        {
            "at": reader.now(),
            "source": str(development.resolve()),
            "index": str(index.resolve()),
            "ids": ids,
            "feature_sha": reader.sha(out / "features.npy"),
            "code_sha": reader.sha(Path(__file__)),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["development", "index", "out"]:
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    make(a.development, a.index, a.out)
