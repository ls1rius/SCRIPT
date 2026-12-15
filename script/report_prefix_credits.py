"""Check reused observations and compare paired outcomes by source video."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_prefix_credits import ARMS, DESIGN, inputs, read, reader, write
from script.report_reference_mask import contrast


def report(root):
    assert reader.sha(root / "design.json") == DESIGN
    src = (ROOT / read(root / "design.json")["source"]).resolve()
    while not (src / "report.json").exists():
        if "Traceback" in (src / "report.log").read_text():
            raise RuntimeError("missing reference")
        time.sleep(5)
    prev = read(src / "report.json")
    base = {r["uid"]: r for r in prev["rows"]}
    records = inputs(ROOT / read(src / "design.json")["source"])
    parts = {p for _, p, _ in records.values()}
    labels = {
        u: g
        for part in parts
        for u, g in read(
            Path(read(part / "protocol.json")["old"]) / "evaluation.json"
        ).items()
    }
    fid = read(root / "fidelity.json")
    replay = read(root / "replay.json")
    rows = []
    deltas = []
    reused = {a: 0 for a in ARMS}
    for d in sorted(root.glob("qa-*")):
        reader.clean.verify(d)
        assert read(d / "control/queue_status.json")["state"] == "complete"
        f = d / "shards/s0"
        deltas.append(read(f / "gate.json")["delta"])
        for k, qs in read(d / "queries.json").items():
            _, _, orig = records[k]
            info = fid["records"][k]
            for a in ARMS:
                assert reader.sha(d / a / k) == replay["records"][k][a]["sha"]
            for u, q in qs.items():
                assert (
                    orig[u]["prompt"] == q["prompt"]
                    and k == labels[u]["video"] == base[u]["key"]
                )
                times = orig[u]["selections"]["low192"]
                row = info["rows"][u]
                assert row["reuse"] == q["same_pixels"]
                pred = base[u]["pred"].copy()
                z = read(f / (u + ".json"))
                assert tuple(z) == ARMS
                for a in ARMS:
                    x = z[a]
                    assert x["times"] == times == q["selections"][a]
                    tag = row["reuse"][a]
                    if tag is not None:
                        assert (
                            x == {"times": times, "reuse_pixels": tag} and tag in pred
                        )
                        assert all(
                            info["rgb_sha"][a][j] == info["rgb_sha"][tag][j]
                            for j in row["pos"]
                        )
                        pred[a] = pred[tag]
                        reused[a] += 1
                    else:
                        assert x["image_tokens"] == 1344 and "reuse_pixels" not in x
                        assert len(x["raw"]) == 4 and np.isfinite(x["raw"]).all()
                        pred[a] = "ABCD"[np.argmax(x["raw"])]
                ok = {a: int(p == labels[u]["answer"]) for a, p in pred.items()}
                assert all(ok[a] == v for a, v in base[u]["ok"].items())
                rows.append(
                    {
                        "key": k,
                        "uid": u,
                        "short": base[u]["short"],
                        "ok": ok,
                        "pred": pred,
                        "reuse": row["reuse"],
                    }
                )
    assert (
        reused == fid["reuse"]
        and len(rows) == len({r["uid"] for r in rows}) == 1096
        and len(deltas) == 4
        and max(deltas) <= 0.05
    )
    result = {
        "at": reader.now(),
        "complete": True,
        "gates": deltas,
        "rows": rows,
        "reuse": reused,
    }
    for tag, subset in [("all", rows), ("short", [r for r in rows if r["short"]])]:
        scores = {a: sum(r["ok"][a] for r in subset) for a in subset[0]["ok"]}
        tests = {
            b: contrast(subset, {"target": 1, b: -1})
            for b in ("uniform", "greedy", "adaptive", "base")
        }
        tests["greedy_minus_uniform"] = contrast(subset, {"greedy": 1, "uniform": -1})
        result[tag] = {"n": len(subset), "totals": scores, "tests": tests}
        print(tag, result[tag])
    passed = {
        a: r["ci_pp"][0] > 0 and r["video_sign_flip_p"] < 0.05
        for a, r in result["all"]["tests"].items()
    }
    result["beats_uniform"] = passed["uniform"]
    result["supports_targeting"] = passed["uniform"] and passed["greedy"]
    write(root / "report.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    report(p.parse_args().out.resolve())
