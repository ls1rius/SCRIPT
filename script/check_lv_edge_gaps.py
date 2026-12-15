"""Posthoc partition of change-vs-spread localization by stored evidence availability."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_edge import read, write, reader, Store, HEADER


def run(root):
    d = read(root / "report.json")
    assert reader.sha(root / "report.json") == read(root / "audit.json")["report"]
    meta = read(root / "metrics.json")
    cells = {}
    for a in "PDF":
        cells[a] = {}
        for x in (0, 1):
            for y in (0, 1):
                rows = [
                    r for r in d["rows"] if r[a + "_stored"] == x and r["U_stored"] == y
                ]
                cells[a][str(x) + str(y)] = dict(
                    n=len(rows),
                    edge=sum(r[a] for r in rows),
                    spread=sum(r["U"] for r in rows),
                )
    gaps = {}
    for a in "PDFU":
        summaries = []
        for k, v in meta.items():
            p = root / "states" / (k + "." + a)
            assert reader.sha(p) == v["arms"][a]["sha"]
            t = (
                np.array(
                    [
                        HEADER.unpack_from(buf)[0]
                        for _, buf in Store.read(p.read_bytes())
                    ]
                )
                / 1000
            )
            with np.load(root / "gpu/shards/s0" / (k + ".npz")) as z:
                first, stop = z["ts"][[0, -1]] / 1000
            delta = np.diff(np.r_[first, t, stop])
            assert delta.min() >= 0
            summaries.append(
                [
                    delta.max(),
                    np.sum(delta**2) / delta.sum(),
                    np.sum(delta[delta >= 60]) / delta.sum(),
                ]
            )
        gaps[a] = np.median(summaries, axis=0).tolist()
    write(root / "gap_posthoc.json", dict(at=reader.now(), cells=cells, gaps=gaps))
    print(cells["P"], gaps)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
