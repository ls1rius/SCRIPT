"""Text-only background for query centering. No test queries used to fit."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.fit_slot_rank import read, reader, write

DESIGN = "bef9fe5236bfc9b497d27541be694fbda4a04c55bb29556cd9248b974b6c8e6a"


def source(root):
    assert reader.sha(root / "design.json") == DESIGN
    plan = read(root / "design.json")
    cfg = read(ROOT / plan["val"] / "design.json")
    data = ROOT / cfg["input"] / "matches.json"
    assert reader.sha(data) == plan["matches_sha"]
    splits = read(data)
    train = splits["train"]
    assert len(train) == 1067 and len({r["id"] for r in train}) == 1067
    assert not {r["video"] for r in train} & {r["video"] for r in splits["val"]}
    return plan, Path(cfg["clip"]), splits


def encode(root):
    import torch
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer

    plan, clip, splits = source(root)
    torch.set_num_threads(4)
    model = (
        CLIPTextModelWithProjection.from_pretrained(clip, local_files_only=True)
        .cpu()
        .eval()
    )
    tok = CLIPTokenizer.from_pretrained(clip, local_files_only=True)
    prompts = [r["query"].strip() for r in splits["train"]] + [""]
    assert all(prompts[:-1])
    chunks = []
    with torch.inference_mode():
        for i in range(0, len(prompts), 32):
            batch = tok(
                prompts[i : i + 32],
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors="pt",
            )
            z = model(**batch).text_embeds
            assert z.dtype == torch.float32 and z.shape[1] == 768
            chunks.append(torch.nn.functional.normalize(z).numpy())
    x = np.vstack(chunks)
    assert np.allclose(np.linalg.norm(x, axis=1), 1.0, atol=2e-6)
    mu = x[:-1].mean(axis=0, dtype=np.float64).astype(np.float32)
    np.save(root / "background.npy", mu)
    np.save(root / "empty.npy", x[-1])
    np.save(root / "train_embeddings.npy", x[:-1])
    meta = {
        "at": reader.now(),
        "design": DESIGN,
        "size": mu.nbytes,
        "norm": float(np.linalg.norm(mu)),
        "total": len(prompts) - 1,
        "unique": len(set(prompts[:-1])),
        "source": plan["matches_sha"],
        "model": reader.sha(clip / "model.safetensors"),
        "files": {p.name: reader.sha(p) for p in sorted(root.glob("*.npy"))},
    }
    write(root / "fit.json", meta)
    print(meta, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    encode(p.parse_args().out.resolve())
