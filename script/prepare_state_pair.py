"""Build fit features from causal windows and freeze before opening validation tapes."""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.capture_fho import inputs, read, reader, write
from script_core.live_index import tape
from script_core.state_pair import BLOCK, FRAME, PHASES, features, overlaps, thumb

DESIGN = "c13502c871f4242aef8e17db121577433229d0625caebdc3625b6ca79fcf6cea"


def events(root):
    assert reader.sha(root / "design.json") == DESIGN
    data = read(root / "input.json")
    records = {}
    for z in data["rows"]:
        r = z["matches"][0]
        k = r["clip"]
        group = records.setdefault(k, {"video": z["video"], "frames": []})
        assert z["video"] == group["video"]
        p = z["pnr"] - r["start"] * 30
        assert 0 <= p < 5400
        group["frames"].append(p)
    return records


def extract(job):
    root, k = job
    cv2.setNumThreads(1)
    d = root / "tapes"
    path = d / (k + ".tape")
    rec = read(d / (k + ".capture.json"))
    assert reader.sha(path) == rec["sha"] and rec["key"] == k
    with path.open("rb") as f:
        images = []
        for j, v in enumerate(tape(f)):
            assert FRAME.unpack_from(v)[0] == 1000 * j
            images.append(thumb(v))
    assert len(images) == 540
    blocks = [features(images[j : j + BLOCK]) for j in range(0, 540, BLOCK)]
    dst = root / "features" / (k + ".npz")
    np.savez_compressed(
        dst, x=np.stack([a for a, _ in blocks]), motion=np.stack([b for _, b in blocks])
    )
    return {"source": rec["source"], "sha": reader.sha(dst), "tape": rec["sha"]}


def fit(root, keys, records):
    import joblib
    import sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier

    starts = np.arange(30)[:, None] * BLOCK + np.arange(PHASES)
    x = np.concatenate([np.load(root / "features" / (k + ".npz"))["x"] for k in keys])
    y = np.concatenate([overlaps(records[k]["frames"], starts).any(-1) for k in keys])
    x = x.reshape(-1, x.shape[-1])
    y = y.reshape(-1)
    assert len(x) == len(y) == 216 * 450
    classifier = HistGradientBoostingClassifier(
        max_iter=120,
        max_leaf_nodes=15,
        learning_rate=0.08,
        min_samples_leaf=60,
        l2_regularization=1,
        early_stopping=False,
        random_state=1213,
    )
    classifier.fit(x, y)
    p = root / "model.joblib"
    joblib.dump(classifier, p)
    info = {
        "at": reader.now(),
        "design": DESIGN,
        "sha": reader.sha(p),
        "bytes": p.stat().st_size,
        "version": sklearn.__version__,
        "train": keys,
        "samples": len(x),
        "dims": x.shape[1],
        "positives": int(y.sum()),
        "feature_source": reader.sha(ROOT / "script_core/state_pair.py"),
    }
    write(root / "fit.json", info)
    print("fit", len(x), int(y.sum()), flush=True)


def run(root):
    groups = inputs(root)
    records = events(root)
    meta = {}
    (root / "features").mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as ex:
        for m in ("train", "val"):
            keys = groups[m]
            if m == "val":
                assert (root / "fit.json").exists()
                while not (root / "captures.json").is_file():
                    if read(root / "capture_progress.json")["failures"]:
                        raise ValueError("failed capture")
                    time.sleep(3)
            for k, z in zip(
                keys, ex.map(extract, [(root, k) for k in keys]), strict=True
            ):
                meta[k] = z
                write(
                    root / "feature_progress.json",
                    {"at": reader.now(), "split": m, "n": len(meta), "total": 355},
                )
            if m == "train":
                fit(root, keys, records)
    assert not {meta[k]["source"] for k in groups["train"]} & {
        meta[k]["source"] for k in groups["val"]
    }
    write(root / "features.json", meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
