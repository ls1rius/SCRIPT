"""Encode a fixed generic vocabulary on CPU, without access to benchmark inputs."""

from pathlib import Path
import sys, json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_key8 import read, write, reader, CLIP
from script_core.packet_key8 import quantize

DESIGN = "97641f8a52967df3ac750841752414fa6484c8c8dd23a32708336b8ce871e527"


def build(root):
    import torch
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer

    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    prompts = [
        cfg["template"].format(v) for labels in cfg["fields"].values() for v in labels
    ]
    tok = CLIPTokenizer.from_pretrained(CLIP, local_files_only=True)
    model = CLIPTextModelWithProjection.from_pretrained(
        CLIP, local_files_only=True
    ).eval()
    with torch.inference_mode():
        x = model(**tok(prompts, padding=True, return_tensors="pt")).text_embeds.numpy()
    keys = np.stack([quantize(y) for y in x])
    assert keys.shape == (64, 768)
    words = json.dumps(
        dict(fields=cfg["fields"], template=cfg["template"]), separators=(",", ":")
    ).encode()
    assert len(words) < 4096
    p = root / "codebook.bin"
    p.write_bytes(words.ljust(4096, b"\0") + keys.tobytes())
    write(
        root / "codebook.json",
        dict(
            sha=reader.sha(p), words=len(words), bytes=p.stat().st_size, design=DESIGN
        ),
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
