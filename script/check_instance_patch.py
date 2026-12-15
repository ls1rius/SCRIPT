"""Instance appearance in a fixed recent window, surviving JPEGs only."""

from pathlib import Path
import sys, io
import numpy as np
import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_instance_vq import (
    collect,
    read,
    reader,
    write,
    unit,
    InstanceBank,
    spread,
    SLOTS,
    matches,
    inference,
)

DESIGN = "916b37343d9202e0ed76bed3564164eb5a69e64804f6864e0955bb6f53909973"


def match(frame, tpl, w, h):
    best = (-np.inf, None)
    for scale in [0.7, 1.0, 1.4]:
        a = max(8, min(336, round(w * scale)))
        b = max(8, min(196, round(h * scale)))
        target = cv2.resize(tpl, (a, b), interpolation=cv2.INTER_LINEAR)
        if not np.any(np.ptp(target, axis=(0, 1))):
            continue
        scores = cv2.matchTemplate(frame, target, cv2.TM_CCOEFF_NORMED)
        _, value, _, (x, y) = cv2.minMaxLoc(scores)
        if value > best[0]:
            best = (value, ((x + a / 2) / 336, (y + b / 2) / 196))
    return best if best[1] else (0.0, None)


def z(x):
    return (x - x.mean()) / max(1e-9, x.std())


def select(state, query, tpls, w, h):
    ids = spread(state.n, SLOTS)[-8:]
    sim = (
        np.stack([state.at(i)[2][1:] for i in ids]).astype(float)
        @ unit(query.astype(float)).T
    )
    text = sim[:, :, 0].max(axis=1)
    crop = sim[:, :, 1].max(axis=1)
    peaks = []
    for i in ids:
        stamp, jpeg = state.evidence(i)
        assert stamp == 1000 * i
        frame = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))
        peaks.append([match(frame, t, w, h) for t in tpls])
    raw, control = np.array([[v[0] for v in row] for row in peaks]).T
    out = {}
    for a, values in dict(
        T=text, P=z(text) + z(raw), C=z(text) + z(control), V=raw, B=z(text) + z(crop)
    ).items():
        j = max(range(len(ids)), key=lambda j: (values[j], j))
        out[a] = dict(
            i=ids[j], center=peaks[j][int(a == "C")][1] if a in "PCV" else None
        )
    return ids, out


def inside(pt, b):
    return bool(
        pt
        and b["x"] <= pt[0] * b["original_width"] < b["x"] + b["width"]
        and b["y"] <= pt[1] * b["original_height"] < b["y"] + b["height"]
    )


def stats(rows):
    totals = {a: sum(r["hits"][a] for r in rows) for a in rows[0]["hits"]}
    tests = {}
    for a, b in [("P", "T"), ("P", "C"), ("B", "T"), ("V", "T"), ("P_box", "C_box")]:
        diff = np.array([r["hits"][a] - r["hits"][b] for r in rows])
        tests[a + "-" + b] = dict(
            inference(np.array([r["video"] for r in rows]), diff),
            gain=int(sum(diff > 0)),
            loss=int(sum(diff < 0)),
        )
    return dict(n=len(rows), totals=totals, tests=tests)


def run(root):
    cv2.setNumThreads(1)
    assert reader.sha(root / "patch_design.json") == DESIGN
    cases = collect(root)
    capture = read(root / "capture.json")
    f = root / "gpu/shards/s0"
    hashes = read(f / "states.json")
    with np.load(f / "queries.npz") as zf:
        ids = zf["ids"].tolist()
        queries = np.concatenate((zf["text"][:, None], zf["crops"]), axis=1)
    recent = {
        r["uid"]: r["routes"]["latest"]["live"]
        for r in read(root / "recency.json")["rows"]
    }
    rows = []
    for u, v in zip(ids, queries, strict=True):
        c = cases[u]
        p = f / (c["clip"] + "_" + str(c["n"]) + ".bin")
        assert reader.sha(p) == hashes[p.name]
        t = root / "exemplars" / (u + ".npy")
        meta = capture[c["crop_clip"]]["crops"][u]
        assert reader.sha(t) == meta["sha"]
        crop = c["crop"]
        w = 336 * crop["width"] / crop["original_width"]
        h = 196 * crop["height"] / crop["original_height"]
        sites, choices = select(InstanceBank(p.read_bytes()), v, np.load(t), w, h)
        assert sites == recent[u][::-1]
        hits = {"covered": int(any(matches(c, i) for i in sites))}
        for a, r in choices.items():
            boxes = matches(c, r["i"])
            hits[a] = int(bool(boxes))
            if a in "PCV":
                hits[a + "_box"] = int(any(inside(r["center"], b) for b in boxes))
        rows.append(
            dict(
                uid=u,
                video=c["video"],
                count=len(sites),
                hits=hits,
                choices=choices,
                tiny=min(w, h) < 8,
                overlap=meta["overlap"],
            )
        )
    s = stats(rows)
    assert len(rows) == 182 and s["totals"]["covered"] == 119
    passed = all(
        s["tests"][k]["ci"][0] > 0 and s["tests"][k]["p"] < 0.05 for k in ["P-T", "P-C"]
    )
    write(
        root / "patch.json",
        dict(
            complete=True,
            at=reader.now(),
            design=DESIGN,
            passed=passed,
            stats=s,
            nonoverlap=stats([r for r in rows if not r["overlap"]]),
            tiny=sum(r["tiny"] for r in rows),
            reads=sum(r["count"] for r in rows),
            rows=rows,
        ),
    )
    print(s["totals"], s["tests"]["P-T"], s["tests"]["P-C"])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
