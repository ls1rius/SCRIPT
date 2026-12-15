"""Encode only prompt text, with no correct option, labels, or video keys."""

import os, sys, time, re, resource
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand import sources, read, write, reader


def main(d):
    cfg = read(d / "design.json")
    src = ROOT / cfg["source"]
    _, _, dense = sources(src)
    ds = read(dense / "design.json")
    base = ROOT / ds["source"] / "gpu"
    qa = ROOT / cfg["qa"]
    assert (
        reader.sha(qa / "frozen_hashes.json")
        == "a96f159a268fda7f0c8f887a9b3e98d57efd715369e652ca489b6cf23ca669a1"
    )
    reader.clean.verify(qa)
    assert (
        reader.sha(base / "queries.json")
        == "b8a05407e0807119cd2b37486478eeb7226473a53a920671c199a64cfd9e9347"
    )
    questions = read(base / "queries.json")
    prompts = read(qa / "queries.json")
    jobs = {}
    for u, v in read(src / "assignments.json").items():
        k = v["key"]
        prompt = prompts["journal_" + k][u]["prompt"]
        bits = re.split(r"\n\([ABCD]\) ", prompt)
        assert len(bits) == 5 and bits[0].strip() == questions[k][u]
        assert prompt == bits[0] + "".join(
            "\n(" + a + ") " + x for a, x in zip("ABCD", bits[1:])
        )
        jobs[u] = dict(key=k, text=[questions[k][u]] + sorted(bits[1:]))
    assert len(jobs) == 1096
    write(d / "jobs.json", jobs)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    import torch
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer

    torch.set_num_threads(8)
    path = Path(read(base / "protocol.json")["clip"])
    model = CLIPTextModelWithProjection.from_pretrained(
        path, local_files_only=True
    ).eval()
    tokenizer = CLIPTokenizer.from_pretrained(path, local_files_only=True)
    texts = sorted(set(t for j in jobs.values() for t in j["text"]))
    inputs = tokenizer(texts, truncation=False, verbose=False)["input_ids"]
    seq = sorted(range(len(texts)), key=lambda i: len(inputs[i]))
    feats = np.zeros((len(seq), 768), np.float32)
    tick = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(seq), 64):
            ids = seq[i : i + 64]
            batch = tokenizer(
                [texts[j] for j in ids],
                padding=True,
                max_length=77,
                truncation=True,
                return_tensors="pt",
            )
            feats[ids] = torch.nn.functional.normalize(
                model(**batch).text_embeds.float()
            ).numpy()
            if i % 640 == 0:
                print(i, len(texts), time.monotonic() - tick, flush=True)
    elapsed = time.monotonic() - tick
    assert np.isfinite(feats).all()
    np.savez(d / "text.npz", texts=texts, features=feats)
    write(
        d / "seal.json",
        dict(
            jobs=reader.sha(d / "jobs.json"),
            sha=reader.sha(d / "text.npz"),
            seconds=elapsed,
            model=reader.sha(path / "model.safetensors"),
            truncated=sum(len(x) > 77 for x in inputs),
            count=len(texts),
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
