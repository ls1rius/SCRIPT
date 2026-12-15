"""Can the reader recover the time and location in a single choice?"""

import sys, io, time
from pathlib import Path
import cv2, numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_instance_swap import (
    inputs,
    read,
    write,
    reader,
    InstanceBank,
    dims,
    match,
)
from script.check_instance_patch import unit, spread, SLOTS
from script.check_instance_swap import inside, pval

DESIGN = "4e56658badb67217b506d3a3d94ea82899b6160237aa6acb17e98efcf596f715"


def predict(state, query, templates, w, h):
    ids = spread(state.n, SLOTS)[-8:]
    text = (
        np.stack([state.at(i)[2][1:] for i in ids]).astype(float)
        @ unit(query.astype(float)).T
    )[:, :, 0].max(axis=1)
    peaks = []
    for i in ids:
        stamp, jpeg = state.evidence(i)
        assert stamp == 1000 * i
        frame = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))
        peaks.append([match(frame, t, 336 * w, 196 * h) for t in templates])
    norm = lambda x: (x - x.mean()) / max(1e-9, x.std())
    best = lambda x: len(x) - 1 - int(np.argmax(x[::-1]))
    out = []
    for col in zip(*peaks):
        raw = np.array([e[0] for e in col])
        out.append(
            dict(
                points=[list(e[1]) if e[1] else None for e in col],
                name=best(text),
                peak=best(raw),
                fusion=best(norm(text) + norm(raw)),
            )
        )
    return ids, out


def run(root):
    cv2.setNumThreads(1)
    src, cases = inputs(root)
    assert reader.sha(root / "retrieval_design.json") == DESIGN
    cfg = read(root / "retrieval_design.json")
    f = src / "gpu/shards/s0"
    for path, key in [
        (root / "pairs.json", "plan"),
        (root / "checked.json", "checked"),
        (f / "queries.npz", "queries"),
    ]:
        assert reader.sha(path) == cfg[key]
    assert reader.sha(root / "report.json") == read(root / "checked.json")["report"]
    old = read(root / "report.json")["rows"]
    orig = {r["uid"]: r for r in read(src / "patch.json")["rows"]}
    pairs = read(root / "pairs.json")["pairs"]
    with np.load(f / "queries.npz") as q:
        queries = dict(
            zip(
                q["ids"].tolist(),
                np.concatenate((q["text"][:, None], q["crops"]), axis=1),
            )
        )
    hashes = read(f / "states.json")
    capture = read(src / "capture.json")
    rows = []
    cpu = 0
    for pair in pairs:
        for u, v in [pair, pair[::-1]]:
            c = cases[u]
            path = f / (c["clip"] + "_" + str(c["n"]) + ".bin")
            assert reader.sha(path) == hashes[path.name]
            state = InstanceBank(path.read_bytes())
            templates = []
            for t in [u, v]:
                p = src / "exemplars" / (t + ".npy")
                assert (
                    reader.sha(p) == capture[cases[t]["crop_clip"]]["crops"][t]["sha"]
                )
                templates.append(np.load(p)[0])
            t0 = time.process_time()
            ids, choices = predict(state, queries[u], templates, *dims(c))
            cpu += time.process_time() - t0
            assert ids == old[u]["ids"]
            row = dict(uid=u, donor=v, indices=ids, choices=choices)
            for a, t, x in zip(["own", "swap"], [u, v], choices):
                assert x["points"] == old[u]["peaks"][t]
                hits = [inside(c, i, pt) for i, pt in zip(ids, x["points"])]
                score = dict(oracle=int(any(hits)))
                for method in ["name", "peak", "fusion"]:
                    j = x[method]
                    score[method] = hits[j] or 0
                    score[method + "_time"] = int(hits[j] is not None)
                if a == "own":
                    for method, b in [("fusion", "P"), ("peak", "V"), ("name", "T")]:
                        j = x[method]
                        assert ids[j] == orig[u]["choices"][b]["i"]
                        if b != "T":
                            assert x["points"][j] == orig[u]["choices"][b]["center"]
                    assert score["fusion"] == orig[u]["hits"]["P_box"]
                row[a] = score
            rows.append(row)
    stats = {}
    for key in rows[0]["own"]:
        matrix = np.array([[r[b][key] for b in ["own", "swap"]] for r in rows])
        delta = (matrix[:, 0] - matrix[:, 1]).reshape(-1, 2).sum(1)
        sims = (
            np.random.default_rng(1213).choice(delta, (10000, len(delta))).mean(1) * 50
        )
        stats[key] = dict(
            own=int(matrix[:, 0].sum()),
            swap=int(matrix[:, 1].sum()),
            p=pval(delta),
            ci=np.percentile(sims, [2.5, 97.5]).tolist(),
        )
    primary = stats["fusion"]
    write(
        root / "retrieval.json",
        dict(
            complete=True,
            design=DESIGN,
            stats=stats,
            cpu=cpu,
            rows=rows,
            passed=primary["p"] < 0.05 and primary["ci"][0] > 0,
        ),
    )
    print(stats, cpu)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
