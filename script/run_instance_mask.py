"""Blind readout from closed snapshots. Response tracks are used only in a later report."""

from pathlib import Path
import sys, io, time, resource
from multiprocessing import Pool
import cv2, numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_instance_swap import inputs, read, write, reader, dims, InstanceBank
from script.read_instance_swap import DESIGN as PRIOR, spread, SLOTS, unit
from script_core.instance_mask import prepare, masks, scores

DESIGN = "36225c07b8b53a87538704be9344405e8d43520c748ba355bf00a41d6d4c6c01"


def solve(job):
    cv2.setNumThreads(1)
    path, sha, uid, donor, paths, (width, height), text = job
    assert reader.sha(path) == sha
    state = InstanceBank(path.read_bytes())
    tpl = []
    for p, h in paths:
        assert reader.sha(p) == h
        tpl.append(np.load(p)[0])
    t0 = time.process_time()
    ids = spread(state.n, SLOTS)[-8:]
    name = (
        np.stack([state.at(i)[2][1:] for i in ids]).astype(float)
        @ unit(text.astype(float))
    ).max(axis=1)
    scales = []
    for scale in [0.7, 1.0, 1.4]:
        w = max(8, min(336, round(336 * width * scale)))
        h = max(8, min(196, round(196 * height * scale)))
        scales.append((w, h, [cv2.resize(t, (w, h)) for t in tpl], masks(h, w)))
    out = {a: [[], []] for a in ["inner", "outer", "full"]}
    for i in ids:
        ms, jpeg = state.evidence(i)
        assert ms == 1000 * i
        img = prepare(np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB")))
        best = {a: [None, None] for a in out}
        for w, h, templates, regions in scales:
            for a, m in regions.items():
                for j, z in enumerate(scores(img, templates, m)):
                    y, x = map(int, np.unravel_index(z.argmax(), z.shape))
                    value = float(z[y, x])
                    if np.isfinite(value) and (
                        best[a][j] is None or value > best[a][j]["score"]
                    ):
                        best[a][j] = dict(
                            score=value,
                            point=[(x + w / 2) / 336, (y + h / 2) / 196],
                            box=[x, y, w, h],
                        )
        for a, v in best.items():
            for j, p in enumerate(v):
                out[a][j].append(p or dict(score=0.0, point=None, box=None))

    def standard(x):
        return (x - x.mean()) / max(1e-9, x.std())

    choices = {}
    for a, both in out.items():
        choices[a] = []
        for seq in both:
            f = standard(name) + standard(np.array([p["score"] for p in seq]))
            choices[a].append(max(range(len(ids)), key=lambda j: (f[j], j)))
    return dict(
        uid=uid,
        donor=donor,
        ids=ids,
        name=name.tolist(),
        peaks=out,
        choices=choices,
        cpu=time.process_time() - t0,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def sources(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    old = ROOT / cfg["source"]
    src, cases = inputs(old)
    assert reader.sha(old / "retrieval_design.json") == PRIOR
    spec = read(old / "retrieval_design.json")
    assert (
        reader.sha(old / "pairs.json") == spec["plan"]
        and reader.sha(old / "retrieval.json") == cfg["retrieval"]
    )
    return old, src, cases, spec


def main(root):
    old, src, cases, spec = sources(root)
    f = src / "gpu/shards/s0"
    assert reader.sha(f / "queries.npz") == spec["queries"]
    with np.load(f / "queries.npz") as z:
        text = dict(zip(z["ids"].tolist(), z["text"], strict=True))
    hashes = read(f / "states.json")
    capture = read(src / "capture.json")
    jobs = []
    for pair in read(old / "pairs.json")["pairs"]:
        for u, v in [pair, pair[::-1]]:
            c = cases[u]
            path = f / (c["clip"] + "_" + str(c["n"]) + ".bin")
            paths = [
                (
                    src / "exemplars" / (t + ".npy"),
                    capture[cases[t]["crop_clip"]]["crops"][t]["sha"],
                )
                for t in [u, v]
            ]
            jobs.append((path, hashes[path.name], u, v, paths, dims(c), text[u]))
    assert len(jobs) == 40
    dest = root / "predictions"
    dest.mkdir()
    with Pool(4) as pool:
        for n, r in enumerate(pool.imap(solve, jobs), 1):
            write(dest / (r["uid"] + ".json"), r)
            write(
                root / "progress.json",
                dict(at=reader.now(), completed=n, planned=len(jobs)),
            )
    write(
        root / "manifest.json",
        {p.stem: reader.sha(p) for p in sorted(dest.glob("*.json"))},
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
