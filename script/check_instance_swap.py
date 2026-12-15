"""Re-score primary swaps from JPEG bytes and enumerate all paired signs."""

from pathlib import Path
import sys, io, itertools
from fractions import Fraction
import numpy as np
from PIL import Image
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_instance_swap import inputs, read, write, reader
from script_core.instance_bank import HEAD, HEADER, ROOM, SIZE, SLOTS


def peak(img, tpl, b):
    scores = []
    for scale in [0.7, 1, 1.4]:
        w, h = [
            max(8, min(dim, round(dim * b[k] / b["original_" + k] * scale)))
            for k, dim in [("width", 336), ("height", 196)]
        ]
        patch = cv2.resize(tpl, (w, h))
        if not np.ptp(patch, axis=(0, 1)).any():
            continue
        v = cv2.matchTemplate(img, patch, cv2.TM_CCOEFF_NORMED)
        y, x = np.unravel_index(v.argmax(), v.shape)
        scores.append((v[y, x], [(2 * int(x) + w) / 672, (2 * int(y) + h) / 392]))
    return max(scores, key=lambda s: s[0])[1] if scores else None


def inside(c, idx, point):
    track = [
        b
        for b in c["track"]
        if -3 <= b["video_frame_number"] - c["start"] - 30 * idx <= 3
    ]
    if not track:
        return None
    return int(
        point is not None
        and any(
            all(
                0 <= p * b["original_" + size] - b[axis] < b[size]
                for p, axis, size in zip(point, "xy", ["width", "height"])
            )
            for b in track
        )
    )


def pval(x):
    sums = np.array([0])
    for j in x:
        if j:
            sums = np.concatenate([sums + j, sums - j])
    return float(np.mean(abs(sums) >= abs(sum(x))))


def main(root):
    cv2.setNumThreads(1)
    src, cases = inputs(root)
    ref = read(root / "report.json")
    assert ref["plan"] == reader.sha(root / "pairs.json")
    pairs = read(root / "pairs.json")["pairs"]
    videos = {cases[u]["video"] for p in pairs for u in p}
    eligible = {
        a["video"]
        for a in cases.values()
        if any(
            a["video"] != b["video"]
            and a["title"].lower().strip() == b["title"].lower().strip()
            for b in cases.values()
        )
    }
    assert len(pairs) * 2 == len(videos) == len(eligible) - 1 == 40
    hashes = read(src / "gpu/shards/s0/states.json")
    fixed = {r["uid"]: r["step"] for r in read(src / "space.json")["rows"]}
    totals = []
    coverage = images = support = 0
    categories = []
    for pair in pairs:
        a, b = [cases[u]["title"].strip().lower() for u in pair]
        assert a == b
        categories.append(a)
        delta = []
        for u, v in [pair, pair[::-1]]:
            c = cases[u]
            r = ref["rows"][u]
            path = src / "gpu/shards/s0" / (c["clip"] + "_" + str(c["n"]) + ".bin")
            assert reader.sha(path) == hashes[path.name]
            buf = path.read_bytes()
            assert len(buf) == SIZE and HEAD.unpack_from(buf)[0] == c["n"]
            hits = [[], []]
            tpl = [np.load(src / "exemplars" / (t + ".npy"))[0] for t in [u, v]]
            n = min(SLOTS, c["n"])
            for j, slot in enumerate(range(max(0, n - 8), n)):
                off = HEAD.size + slot * ROOM
                ms, length = HEADER.unpack_from(buf, off)
                i = ms // 1000
                assert ms == 1000 * r["ids"][j] and 30 * i < c["limit"]
                img = np.asarray(
                    Image.open(io.BytesIO(buf[off + 8 : off + 8 + length])).convert(
                        "RGB"
                    )
                )
                images += 1
                for l, t in enumerate([u, v]):
                    point = peak(img, tpl[l], c["crop"])
                    assert point == r["peaks"][t][j]
                    hit = inside(c, i, point)
                    if i == fixed[u]:
                        assert (hit or 0) * 840 == r["scores"][t]["fixed"]
                    if hit is not None:
                        hits[l].append(hit)
            coverage += int(bool(hits[0]))
            support += len(hits[0])
            scores = []
            for t, values in zip([u, v], hits):
                rate = Fraction(sum(values), len(values) or 1)
                assert 840 * rate == r["scores"][t]["rate"]
                assert (values or [0])[-1] * 840 == r["scores"][t]["nearest"]
                scores.append(int(840 * rate))
            delta.append(scores[0] - scores[1])
        totals.append(sum(delta))
    d = np.array(totals)
    test = ref["stats"]["rate"]
    signs = np.arange(1 << len(d), dtype=np.int64)
    signed = np.zeros_like(signs)
    for i, m in enumerate(d):
        signed += m * (1 - 2 * ((signs >> i) & 1))
    assert np.mean(abs(signed) >= abs(d.sum())) == test["p"] == pval(d)
    idx = np.random.default_rng(1213).integers(len(d), size=(10000, len(d)))
    np.testing.assert_allclose(
        np.percentile(d[idx].mean(1) * 100 / 1680, [2.5, 97.5]), test["ci"]
    )
    sensitivity = {}
    for label, g in [("pair", np.arange(len(d))), ("category", np.array(categories))]:
        vals = [d[g != k] for k in np.unique(g)]
        ps = [pval(v) for v in vals]
        effects = [v.mean() / 16.8 for v in vals]
        sensitivity[label] = dict(
            n=len(vals),
            p=[min(ps), max(ps)],
            pp=[min(effects), max(effects)],
            significant=sum(p < 0.05 for p in ps),
        )
    print(images, support, coverage, sensitivity)
    write(
        root / "checked.json",
        dict(
            report=reader.sha(root / "report.json"),
            images=images,
            support=support,
            coverage=coverage,
            signs=len(signs),
            delta1680=totals,
            categories=categories,
            sensitivity=sensitivity,
        ),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
