"""Whole-video inference for the pre-specified fixed-byte experiment."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_reference_mask import contrast
from script.run_equal_bytes import DESIGN, read, reader, top16, write
from script_core.equal_bytes import LIMIT, SMALL
from script_core.long_memory import COUNT


def collect(root):
    assert reader.sha(root / "design.json") == DESIGN
    rows = []
    lengths = []
    seen = set()
    for j in range(3):
        part = root / f"part-{j}"
        reader.clean.verify(part)
        assert reader.sha(part / "design.json") == DESIGN
        folder = part / "shards/s0"
        prog = read(folder / "progress.json")
        assert (
            prog["completed"]
            == prog["planned"]
            == read(part / "protocol.json")["questions"]
        )
        assert read(folder / "gate.json")["delta"] <= 0.05
        gold = read(part / "evaluation.json")
        archived = read(part / "archived.json")
        sizes = read(part / "lengths.json")
        sources = read(part / "sources.json")
        for key, qs in read(part / "queries.json").items():
            assert key not in seen
            seen.add(key)
            source = Path(sources[key])
            cases = read(source / "cases.json")[key]
            old_labels = read(source / "evaluation.json")
            grid = read(source / "sources.json")[key]["grids"]["k192"]
            assert (
                len(sizes[key]) == COUNT
                and (part / "data" / (key + ".small")).stat().st_size
                == COUNT * SMALL + 4
                <= LIMIT
            )
            lengths.extend(sizes[key])
            scores = read(folder / f"{key}.retrieval.json")
            assert scores["uids"] == list(qs) == list(cases) and scores["times"] == grid
            for uid, v in zip(qs, scores["scores"], strict=True):
                assert (
                    np.isfinite(v).all()
                    and cases[uid]["prompt"] == qs[uid]["prompt"]
                    and old_labels[uid] == gold[uid]
                )
                old = read(source / "shards/s0" / f"{uid}.json")
                assert archived[uid] == {a: old[a] for a in ("k64", "k192")}
                r = read(folder / f"{uid}.json")
                assert set(r) == {"compact", "original_pixels"}
                chosen = top16(grid, v, range(COUNT))
                assert chosen == r["compact"]["times"] == r["original_pixels"]["times"]
                r.update(archived[uid])
                b = gold[uid]["bounds"]
                row = {
                    "key": key,
                    "uid": uid,
                    "shared": len(set(chosen) & set(r["k192"]["times"])),
                    "ok": {},
                    "pred": {},
                    "hit": {},
                }
                for k, x in r.items():
                    assert (
                        x["image_tokens"] == 1344
                        and len(x["raw"]) == 4
                        and np.isfinite(x["raw"]).all()
                    )
                    pred = "ABCD"[np.argmax(x["raw"])]
                    row["pred"][k] = pred
                    row["ok"][k] = pred == gold[uid]["answer"]
                    if b and 1 <= b[1] - b[0] <= 60:
                        row["hit"][k] = any(b[0] <= t < b[1] for t in x["times"])
                rows.append(row)
    assert len(seen) == 83 and len(rows) == len({r["uid"] for r in rows}) == 1274
    assert len(lengths) == COUNT * 83 and all(
        8 < y <= min(x, SMALL) for x, y in lengths
    )
    return rows, np.asarray(lengths)


def report(root):
    rows, lengths = collect(root)
    metrics = {
        k: {
            "correct": sum(r["ok"][k] for r in rows),
            "hit": sum(r["hit"].get(k, False) for r in rows),
        }
        for k in rows[0]["ok"]
    }
    assert (
        metrics["k64"]["correct"] == 508
        and metrics["k192"]["correct"] == 535
        and sum(bool(r["hit"]) for r in rows) == 900
    )
    comparisons = {}
    for i, (a, b) in enumerate(
        [
            ("compact", "k64"),
            ("compact", "k192"),
            ("compact", "original_pixels"),
            ("original_pixels", "k192"),
        ]
    ):
        name = a + "_vs_" + b
        value = contrast(rows, {a: 1, b: -1}, i < 2)
        if i < 2:
            value["threshold_pp"] = [0, -3][i]
            value["supported"] = bool(value["ci_pp"][0] > value["threshold_pp"])
        value["prediction_changes"] = sum(r["pred"][a] != r["pred"][b] for r in rows)
        comparisons[name] = value
    obj = {
        "at": reader.now(),
        "complete": True,
        "metrics": metrics,
        "comparisons": comparisons,
        "shared_frames": float(np.mean([r["shared"] for r in rows])),
        "frame_count": len(lengths),
        "transcoded": int((lengths[:, 0] > SMALL).sum()),
        "mean_bytes": lengths.mean(0).tolist(),
    }
    print(obj)
    write(root / "report.json", dict(obj, rows=rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    report(p.parse_args().out.resolve())
