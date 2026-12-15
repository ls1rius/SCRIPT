"""Check a reconstructed block-start archive against independent CLIP and reader passes."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from script.run_online_pilot import read, reader, write


def available(folder, name):
    out = {}
    for file in sorted(folder.glob("*/report.json")):
        root = file.parent
        report = read(file)
        if "complete" not in report:
            assert read(root / "control/queue_status.json")["state"] == "complete"
            assert report["all"]["n"] == read(root / "protocol.json")["questions"]
        elif not report["complete"]:
            continue
        for key in read(root / name):
            assert key not in out
            out[key] = root
    return out


def verify(series, curve, study):
    base = available(series / "qa", "queries.json")
    direct = available(curve / "test", "cases.json")
    arms = available(study / "qa", "queries.json")
    counts = {
        "stored": 0,
        "retrieval_videos": 0,
        "queries": 0,
        "logits": 0,
        "max_clip_delta": 0.0,
        "max_reader_delta": 0.0,
    }
    ids = []
    for state in sorted((study / "states").iterdir()):
        source = series / "states" / state.name
        if (
            not (source / "metadata.json").exists()
            or not (state / "meta.json").exists()
        ):
            continue
        m = read(state / "meta.json")
        assert m["samples"] == read(source / "metadata.json")["samples"]
        if m["short"]:
            continue
        if reader.sha(source / "compressed.bin") != m["hashes"]["first"]:
            raise ValueError(state)
        for name in ["phase", "high", "low"]:
            assert reader.sha(state / (name + ".bin")) == m["hashes"][name]
        counts["stored"] += 1
        key = state.name
        if key not in arms or key not in base:
            continue
        left = base[key] / "shards/s0"
        right = arms[key] / "shards/s0"
        a = read(left / f"{key}.retrieval.json")
        b = read(right / f"{key}.retrieval.json")
        assert a["uids"] == b["uids"]
        diff = float(
            np.max(np.abs(np.subtract(a["scores"], b["banks"]["first"]["scores"])))
        )
        counts["max_clip_delta"] = max(diff, counts["max_clip_delta"])
        counts["retrieval_videos"] += 1
        for uid in a["uids"]:
            anchor = read(right / f"{uid}.json")["first"]
            if anchor["times"] != read(left / f"{uid}.json")["top"]["times"]:
                raise ValueError(("selection changed", key, uid))
            ids.append(uid)
            counts["queries"] += 1
            if key in direct:
                ref = read(direct[key] / "shards/s0" / f"{uid}.json")["k192"]
                assert ref["times"] == anchor["times"]
                diff = float(np.max(np.abs(np.subtract(ref["raw"], anchor["raw"]))))
                if diff > 0.05:
                    raise ValueError(("logits changed", key, uid, diff))
                counts["max_reader_delta"] = max(diff, counts["max_reader_delta"])
                counts["logits"] += 1
    return {"at": reader.now(), "counts": counts, "uids": ids}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["series", "curve", "study"]:
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    report = verify(a.series, a.curve, a.study)
    write(a.study / "anchor_check.json", report)
    print(report["counts"])
