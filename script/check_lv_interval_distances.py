"""Offline comparison of original and position-matched controls at equal display size."""

from pathlib import Path
import sys
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_interval_fixed import packets, frame, sha, read, write, reader


def compare(root):
    d = root / "7b"
    reader.clean.verify(d)
    cases = read(d / "candidates.json")
    groups = {}
    for u, v in cases.items():
        if v and v["changed"]:
            groups.setdefault(v["bank"], []).append((u, v))
    rows = []
    for k, c in groups.items():
        p = d / "banks" / k
        if not p.exists():
            prior = ROOT / read(root / "design.json")["source"]
            s = read(prior / "7b/candidates.json")[c[0][0]]["aliases"]["H"][0]
            p = ROOT / s / "banks" / k
        _, ts, ims = packets(p)
        images = dict(zip(ts, ims, strict=True))
        for u, v in c:
            a, b, z = [
                np.asarray(
                    frame(images[v[key]])
                    .convert("RGB")
                    .resize((48, 28), Image.Resampling.BOX),
                    dtype=np.float64,
                )
                for key in ["target", "old", "control"]
            ]
            rows.append(
                dict(
                    uid=u,
                    key=v["key"],
                    old=float(np.abs(a - b).mean()),
                    fixed=float(np.abs(a - z).mean()),
                    old_gap=abs(v["target"] - v["old"]),
                    gap=v["distance"],
                )
            )
    assert len(rows) == 147
    stats = {}
    for a, b in [("old", "fixed"), ("old_gap", "gap")]:
        x, y = [np.array([r[m] for r in rows]) for m in (a, b)]
        stats[b] = dict(
            old_median=float(np.median(x)),
            new_median=float(np.median(y)),
            closer=int(sum(y < x)),
            equal=int(sum(y == x)),
            further=int(sum(y > x)),
            new_zero=int(sum(y == 0)),
        )
    print(stats)
    write(
        root / "distances.json",
        dict(stats=stats, sha=sha(d / "candidates.json"), rows=rows),
    )


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
