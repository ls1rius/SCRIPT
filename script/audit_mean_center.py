"""Evaluate frozen development text mean subtraction at the two 192-key endpoints."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.fit_slot_rank import banks, lv_banks, lv_labels, read, reader, write
from script.report_reference_mask import contrast


def choose(stream, prior):
    selected = {}
    for k, us, keys, t, s in stream:
        v = keys.astype(float)
        avg = (v / np.linalg.norm(v, axis=1, keepdims=True)) @ prior
        for u, z in zip(us, s, strict=True):
            assert u not in selected
            positions = {
                a: np.argsort(-w, kind="stable")[:16]
                for a, w in (
                    ("raw", z),
                    ("half", z - 0.5 * avg),
                    ("center", z - avg),
                    ("prior", avg),
                )
            }
            selected[u] = {
                "clip": k,
                "times": {a: t[sorted(ix)].tolist() for a, ix in positions.items()},
                "residual": {
                    a: (z[ix] - avg[ix]).tolist() for a, ix in positions.items()
                },
            }
    return selected


def evaluate(picks, labels):
    rows = []
    for u, p in picks.items():
        if u not in labels:
            continue
        g = labels[u]
        assert g["clip"] == p["clip"]
        hits = {
            a: int(any(g["lo"] <= t < g["hi"] for t in ts))
            for a, ts in p["times"].items()
        }
        rows.append({"uid": u, "key": g["video"], "ok": hits})
    base = contrast(rows, {"center": 1, "raw": -1})
    return {
        "n": len(rows),
        "totals": {a: sum(r["ok"][a] for r in rows) for a in rows[0]["ok"]},
        "primary": base,
        "half": contrast(rows, {"half": 1, "raw": -1}),
        "passed": base["ci_pp"][0] > 0 and base["video_sign_flip_p"] < 0.05,
        "residual_quantiles": {
            a: np.quantile(
                [p["residual"][a] for p in picks.values()], [0.1, 0.5, 0.9]
            ).tolist()
            for a in rows[0]["ok"]
        },
        "rows": rows,
    }


def run(root):
    spec = read(root / "design.json")
    src = ROOT / spec["prior"]
    assert reader.sha(src / "prior.npy") == read(src / "replay.json")["prior"]
    prior = np.load(src / "prior.npy")
    lv = ROOT / spec["lv"]
    val = ROOT / spec["nlq"]
    result = {}
    for tag, stream in [("nlq", banks(val, False)), ("lv", lv_banks(lv))]:
        picks = choose(stream, prior)
        write(root / (tag + "_choices.json"), picks)
        labels = (
            lv_labels(lv)
            if tag == "lv"
            else {
                g["id"]: g
                for g in read(
                    ROOT / read(val / "design.json")["input"] / "matches.json"
                )["val"]
            }
        )
        d = evaluate(picks, labels)
        anchor = read((lv if tag == "lv" else val) / "report.json")["rows"]
        assert {r["uid"]: r["ok"]["raw"] for r in d["rows"]} == {
            r["uid"]: r["ok"]["raw"] if tag == "lv" else r["hits"]["W8"] for r in anchor
        }
        result[tag] = d
        print(tag, d["totals"], d["primary"])
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "run_qa": result["lv"]["passed"],
            "transfer": all(x["passed"] for x in result.values()),
            **result,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
