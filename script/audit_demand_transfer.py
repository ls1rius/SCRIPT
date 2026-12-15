"""Separate generic retrieval demand from annotation coverage, equal weight per query."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.fit_slot_rank import banks, lv_banks, lv_labels, read, reader, write


def summarize(rows, field):
    groups = {}
    for r in rows:
        if field not in r:
            continue
        pair = groups.setdefault(r["video"], [0.0, 0])
        pair[0] += r[field]
        pair[1] += 1
    arr = np.array(list(groups.values()))
    sample = np.random.default_rng(1213).integers(len(arr), size=(10000, len(arr)))
    draws = arr[sample].sum(axis=1)
    estimates = draws[:, 0] / draws[:, 1]
    return {
        "n": int(arr[:, 1].sum()),
        "videos": len(arr),
        "mean": arr[:, 0].sum() / arr[:, 1].sum(),
        "ci": np.quantile(estimates, [0.025, 0.975]).tolist(),
    }


def examine(stream, labels, prior, online=None):
    rows = []
    for k, us, keys, t, s in stream:
        if online:
            flag = np.array(online[k]["flags"]["adaptive"])
        else:
            x = keys.astype(float)
            score = (x / np.linalg.norm(x, axis=1, keepdims=True)) @ prior
            flag = np.argsort(np.argsort(-score, kind="stable")) < 64
        assert flag.sum() == 64
        for i, u in enumerate(us):
            pos = np.argsort(-s[i], kind="stable")[:16]
            video = k if u not in labels else labels[u]["video"]
            r = {"uid": u, "video": video, "selected": float(flag[pos].mean())}
            rows.append(r)
            if u not in labels:
                continue
            g = labels[u]
            mask = (t >= g["lo"]) & (t < g["hi"])
            inner = pos[mask[pos]]
            outer = pos[~mask[pos]]
            r["covered"] = int(mask.any())
            r["hit"] = int(bool(len(inner)))
            if mask.any():
                r["stored_target"] = float(flag[mask].mean())
            if len(inner) and len(outer):
                r["inside"] = float(flag[inner].mean())
                r["outside"] = float(flag[outer].mean())
                r["difference"] = r["inside"] - r["outside"]
    return {
        **{
            f: summarize(rows, f)
            for f in [
                "selected",
                "covered",
                "hit",
                "stored_target",
                "inside",
                "outside",
                "difference",
            ]
        },
        "rows": rows,
    }


def run(root):
    spec = read(root / "design.json")
    src = ROOT / spec["prior"]
    assert reader.sha(src / "prior.npy") == read(src / "replay.json")["prior"]
    prior = np.load(src / "prior.npy")
    lv = ROOT / spec["lv"]
    nlq = ROOT / spec["nlq"]
    val = {
        r["id"]: r
        for r in read(ROOT / read(nlq / "design.json")["input"] / "matches.json")["val"]
    }
    rec = read(src / "fidelity.json")["records"]
    results = {
        "lv": examine(lv_banks(lv), lv_labels(lv), prior),
        "online": examine(lv_banks(lv), lv_labels(lv), prior, rec),
        "nlq": examine(banks(nlq, False), val, prior),
    }
    for tag, r in results.items():
        assert len(r["rows"]) == r["selected"]["n"] == (444 if tag == "nlq" else 1096)
        assert sum(q.get("hit", 0) for q in r["rows"]) == (250 if tag == "nlq" else 428)
        assert sum(q.get("covered", 0) for q in r["rows"]) == (
            436 if tag == "nlq" else 724
        )
        if tag != "nlq":
            assert np.isclose(
                r["selected"]["mean"],
                read(src / "fidelity.json")["pos"]["flags"][
                    "adaptive" if tag == "online" else "offline"
                ],
            )
        print(
            tag,
            {
                f: r[f]
                for f in (
                    "selected",
                    "stored_target",
                    "inside",
                    "outside",
                    "difference",
                )
            },
        )
    write(root / "report.json", {"at": reader.now(), "complete": True, **results})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
