"""Cross-video, same-title crop swaps on closed snapshots only."""

import io, itertools, math, sys, time
from pathlib import Path
import networkx as nx
import numpy as np
import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_instance_patch import (
    reader,
    read,
    write,
    InstanceBank,
    spread,
    SLOTS,
    match,
    inside,
    matches,
)
from script.report_mid_ties import exact_flip

DESIGN = "59099931bd148f7a61fd6703f34fc78c992a19eee5074398954fa33a82c096b9"


def dims(c):
    b = c["crop"]
    return b["width"] / b["original_width"], b["height"] / b["original_height"]


def plan(cases):
    choices = {}
    donors = {}
    for u, v in itertools.combinations(sorted(cases), 2):
        a, b = cases[u], cases[v]
        if (
            a["video"] == b["video"]
            or a["title"].strip().lower() != b["title"].strip().lower()
        ):
            continue
        donors.setdefault(u, []).append(v)
        donors.setdefault(v, []).append(u)
        pair = tuple(sorted((a["video"], b["video"])))
        cost = sum(abs(math.log(i / j)) for i, j in zip(dims(a), dims(b)))
        row = (cost, u, v)
        choices[pair] = min(choices.get(pair, row), row)
    g = nx.Graph()
    for (i, j), (cost, u, v) in sorted(choices.items()):
        g.add_edge(i, j, weight=-round(1e6 * cost))
    edges = nx.max_weight_matching(g, maxcardinality=True)
    pairs = sorted([list(choices[tuple(sorted(e))][1:]) for e in edges])
    assert len({cases[x]["video"] for pair in pairs for x in pair}) == 2 * len(pairs)
    return dict(pairs=pairs, donors=donors, version=nx.__version__)


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    assert all(reader.sha(src / n) == h for n, h in cfg["hashes"].items())
    return src, read(src / "cases.json")


def summary(pairs, rows):
    out = {}
    for name in ["rate", "fixed", "nearest"]:
        scores = np.array(
            [
                [[rows[u]["scores"][t][name] for t in [u, v]] for u, v in [p, p[::-1]]]
                for p in pairs
            ]
        )
        delta = (scores[:, :, 0] - scores[:, :, 1]).sum(axis=1)
        seed = np.random.default_rng(1213)
        boot = seed.choice(delta, size=(10000, len(delta))).mean(1) / 16.8
        out[name] = dict(
            own=float(scores[:, :, 0].mean() / 840),
            swap=float(scores[:, :, 1].mean() / 840),
            delta_pp=float(delta.mean() / 16.8),
            ci=np.percentile(boot, [2.5, 97.5]).tolist(),
            p=exact_flip(delta.tolist()),
            positive=int(sum(delta > 0)),
            negative=int(sum(delta < 0)),
        )
    return out


def run(root):
    cv2.setNumThreads(1)
    src, cases = inputs(root)
    lock = root / "pairs.json"
    assignment = read(lock)
    assert assignment == plan(cases)
    f = src / "gpu/shards/s0"
    hashes = read(f / "states.json")
    capture = read(src / "capture.json")
    old = {r["uid"]: r for r in read(src / "space.json")["rows"]}
    templates = {}
    for u in assignment["donors"]:
        p = src / "exemplars" / (u + ".npy")
        assert reader.sha(p) == capture[cases[u]["crop_clip"]]["crops"][u]["sha"]
        templates[u] = np.load(p)[0]
    rows = {}
    clock = time.process_time()
    for u, others in assignment["donors"].items():
        c = cases[u]
        p = f / (c["clip"] + "_" + str(c["n"]) + ".bin")
        assert reader.sha(p) == hashes[p.name]
        state = InstanceBank(p.read_bytes())
        assert state.n == c["n"]
        ids = spread(state.n, SLOTS)[-8:]
        w, h = dims(c)
        peaks = {t: [] for t in [u, *others]}
        for i in ids:
            stamp, jpg = state.evidence(i)
            assert stamp == 1000 * i and 30 * i < c["limit"]
            frame = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"))
            for t in peaks:
                peaks[t].append(match(frame, templates[t], 336 * w, 196 * h)[1])
        boxes = [matches(c, i) for i in ids]
        live = [j for j, b in enumerate(boxes) if b]
        scores = {}
        for t, pts in peaks.items():
            hits = [
                int(any(inside(pt, b) for b in group)) for pt, group in zip(pts, boxes)
            ]
            scores[t] = dict(
                rate=sum(hits) * (840 // max(1, len(live))),
                fixed=840 * hits[ids.index(old[u]["step"])],
                nearest=840 * hits[live[-1]] if live else 0,
            )
        assert scores[u]["fixed"] == 840 * old[u]["target"]
        rows[u] = dict(ids=ids, live=live, peaks=peaks, scores=scores)
    stats = summary(assignment["pairs"], rows)
    all_stats = {}
    for name in stats:
        own = [r["scores"][u][name] for u, r in rows.items()]
        swap = [
            np.mean([r["scores"][t][name] for t in assignment["donors"][u]])
            for u, r in rows.items()
        ]
        all_stats[name] = dict(
            own=float(np.mean(own) / 840), swap=float(np.mean(swap) / 840)
        )
    s = stats["rate"]
    write(
        root / "report.json",
        dict(
            complete=True,
            design=DESIGN,
            plan=reader.sha(lock),
            cpu=time.process_time() - clock,
            images=sum(len(r["ids"]) for r in rows.values()),
            stats=stats,
            all_queries=all_stats,
            rows=rows,
            passed=s["ci"][0] > 0 and s["p"] < 0.05,
        ),
    )
    print(stats, all_stats)


if __name__ == "__main__":
    root = Path(sys.argv[2])
    if sys.argv[1] == "plan":
        _, cases = inputs(root)
        data = plan(cases)
        assert not (root / "pairs.json").exists()
        write(root / "pairs.json", data)
        print(len(data["pairs"]), len(data["donors"]))
    elif sys.argv[1] == "run":
        run(root)
