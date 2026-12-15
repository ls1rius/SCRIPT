"""Hold all selected timestamps and original keys fixed while varying read-image compression."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_double_grid import inputs
from script.read_webp_grid import DESIGN, WebGrid, read, reader, write
from script.report_double_grid import contrast


def stats(root):
    h = read(root / "hashes.json")
    assert len(h) == 83
    return {
        "psnr_db": float(
            10 * np.log10(255**2 / np.mean([r["mse"] for r in h.values()]))
        ),
        "mean_bytes": float(np.mean([r["mean_bytes"] for r in h.values()])),
        "resized": sum(r["resized"] for r in h.values()),
        "ms_per_image": sum(r["cpu_seconds"] for r in h.values()) * 1000 / (384 * 83),
    }


def report(root):
    assert reader.sha(root / "design.json") == DESIGN
    src = (ROOT / read(root / "design.json")["source"]).resolve()
    records = inputs(src)
    parts = {p for _, p, _ in records.values()}
    labels = {
        u: g
        for part in parts
        for u, g in read(
            Path(read(part / "protocol.json")["old"]) / "evaluation.json"
        ).items()
    }
    rows = {r["uid"]: r for r in read(src / "report.json")["rows"]}
    hashes = read(root / "hashes.json")
    deltas = []
    seen = set()
    for d in sorted(root.glob("qa-*")):
        reader.clean.verify(d)
        assert read(d / "control/queue_status.json")["state"] == "complete"
        f = d / "shards/s0"
        deltas.append(read(f / "gate.json")["delta"])
        for k, qs in read(d / "queries.json").items():
            _, _, orig = records[k]
            path = d / "banks" / k
            assert (
                reader.sha(path) == hashes[k]["sha"] and path.stat().st_size == 1048324
            )
            stamps = set(WebGrid.restore(path.read_bytes()).times())
            for u, q in qs.items():
                assert u not in seen and q["prompt"] == orig[u]["prompt"]
                seen.add(u)
                r = rows[u]
                assert r["key"] == k == labels[u]["video"]
                z = read(f / (u + ".json"))
                assert set(z) == {"web192", "web384"}
                for a, x in z.items():
                    assert (
                        x["times"]
                        == q["selections"][a]
                        == orig[u]["selections"][a.replace("web", "low")]
                    )
                    assert len(x["times"]) == 16 and set(x["times"]) <= stamps
                    assert (
                        x["image_tokens"] == 1344
                        and len(x["raw"]) == 4
                        and np.isfinite(x["raw"]).all()
                    )
                    p = "ABCD"[max(range(4), key=x["raw"].__getitem__)]
                    r["pred"][a] = p
                    r["ok"][a] = int(p == labels[u]["answer"])
    assert (
        len(deltas) == 4
        and max(deltas) <= 0.05
        and seen == set(rows)
        and len(rows) == 1096
    )
    result = {
        "at": reader.now(),
        "complete": True,
        "gates": deltas,
        "codec": stats(root),
        "rows": list(rows.values()),
    }
    for tag, subset in [
        ("all", list(rows.values())),
        ("short", [r for r in rows.values() if r["short"]]),
    ]:
        res = {
            "n": len(subset),
            "totals": {
                a: sum(int(r["ok"][a]) for r in subset)
                for a in ("base", "low192", "low384", "web192", "web384")
            },
        }
        for name, a, b in [
            ("primary", "web384", "base"),
            ("codec", "web384", "low384"),
            ("density", "web384", "web192"),
            ("quality", "web192", "base"),
        ]:
            res[name] = contrast(subset, {a: 1, b: -1})
        result[tag] = res
        print(tag, res)
    write(root / "report.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    report(p.parse_args().out.resolve())
