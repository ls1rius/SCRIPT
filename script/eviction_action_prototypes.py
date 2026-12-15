"""CPU-only global action vocabulary for a single-frame diagnostic."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_key8 import CLIP, read, reader, write

DESIGN = "bde50971f1947e3bdc00a685f941004e63b96e2acc31c816f8d5ee34ba170d64"


def run(root):
    import torch
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer

    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    prompts = [spec["template"].format(a) for a in spec["actions"]] + [
        spec["background"]
    ]
    model = CLIPTextModelWithProjection.from_pretrained(
        CLIP, local_files_only=True
    ).eval()
    tokens = CLIPTokenizer.from_pretrained(CLIP, local_files_only=True)(
        prompts, padding=True, return_tensors="pt"
    )
    with torch.inference_mode():
        x = torch.nn.functional.normalize(model(**tokens).text_embeds.float()).numpy()
    assert x.shape == (33, 768) and np.isfinite(x).all()
    p = root / "actions.npy"
    np.save(p, x, allow_pickle=False)
    write(
        root / "actions.json",
        dict(prompts=prompts, sha=reader.sha(p), design=DESIGN, bytes=x.nbytes),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
