"""Separate spatial alignment from temporal retrieval with one identical stored JPEG."""

import sys, io
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_instance_patch import (
    collect,
    read,
    reader,
    write,
    match,
    matches,
    inside,
    inference,
    InstanceBank,
)


def stats(rows):
    names = ["target", "control", "center", "location"]
    totals = {k: sum(r[k] for r in rows) for k in names}
    tests = {}
    for name in names[1:]:
        z = np.array([r["target"] - r[name] for r in rows])
        tests[name] = dict(
            inference(np.array([r["video"] for r in rows]), z),
            gain=int(sum(z > 0)),
            loss=int(sum(z < 0)),
        )
    return dict(
        n=len(rows),
        time_hits=sum(r["time_hit"] for r in rows),
        totals=totals,
        tests=tests,
    )


def run(root):
    cv2.setNumThreads(1)
    cases = collect(root)
    f = root / "gpu/shards/s0"
    hashes = read(f / "states.json")
    capture = read(root / "capture.json")
    rows = []
    for old in read(root / "patch.json")["rows"]:
        u = old["uid"]
        c = cases[u]
        p = f / (c["clip"] + "_" + str(c["n"]) + ".bin")
        assert reader.sha(p) == hashes[p.name]
        state = InstanceBank(p.read_bytes())
        target = root / "exemplars" / (u + ".npy")
        assert reader.sha(target) == capture[c["crop_clip"]]["crops"][u]["sha"]
        templates = np.load(target)
        step = old["choices"]["T"]["i"]
        ref = c["crop"]
        w, h = ref["original_width"], ref["original_height"]
        result = {}

        def check(i, pt):
            return int(any(inside(pt, b) for b in matches(c, i)))

        def peak(i, j):
            stamp, jpeg = state.evidence(i)
            assert stamp == i * 1000
            rgb = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))
            return match(
                rgb, templates[j], 336 * ref["width"] / w, 196 * ref["height"] / h
            )[1]

        for j, (a, b) in enumerate([("target", "P"), ("control", "C")]):
            orig = old["choices"][b]
            pos = peak(orig["i"], j)
            assert (list(pos) if pos else None) == orig["center"]
            assert check(orig["i"], pos) == old["hits"][b + "_box"]
            result[a] = check(step, peak(step, j))
        result["center"] = check(step, (0.5, 0.5))
        result["location"] = check(
            step,
            ((ref["x"] + ref["width"] / 2) / w, (ref["y"] + ref["height"] / 2) / h),
        )
        rows.append(
            dict(
                uid=u,
                video=c["video"],
                step=step,
                time_hit=int(bool(matches(c, step))),
                overlap=old["overlap"],
                **result
            )
        )
    s = stats(rows)
    assert s["time_hits"] == 55 and len(rows) == 182
    write(
        root / "space.json",
        dict(
            complete=True,
            at=reader.now(),
            design=reader.sha(root / "space_design.json"),
            stats=s,
            nonoverlap=stats([r for r in rows if not r["overlap"]]),
            rows=rows,
        ),
    )
    print(s["totals"], s["tests"]["control"])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
