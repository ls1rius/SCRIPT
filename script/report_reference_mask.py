"""Paired analysis for a frozen reference-conditional intervention."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_order_readers import sign_flip
from script.run_reference_mask import (
    ARMS,
    DESIGN,
    PAIRS,
    build,
    parts,
    read,
    reader,
    write,
)


def contrast(rows, terms, primary=False):
    videos = {}
    changes = []
    for r in rows:
        d = sum(int(r["ok"][arm]) * w for arm, w in terms.items())
        v = videos.setdefault(r["key"], [0, 0])
        v[0] += d
        v[1] += 1
        changes.append(d)
    a = np.array(list(videos.values()))
    n = len(a)
    draws = np.random.default_rng(1213).integers(n, size=(10000, n))
    sums = a[draws].sum(1)
    alpha = 0.0125 if primary else 0.025
    ci = np.quantile(100 * sums[:, 0] / sums[:, 1], [alpha, 1 - alpha]).tolist()
    return {
        "terms": terms,
        "n": len(rows),
        "videos": n,
        "histogram": {str(x): changes.count(x) for x in sorted(set(changes))},
        "net": sum(changes),
        "pp": 100 * np.mean(changes),
        "ci_pp": ci,
        "level": 1 - 2 * alpha,
        "video_sign_flip_p": sign_flip(a[:, 0]),
    }


def analyze(rows, primary=False):
    comparisons = {kind: {a: 1, b: -1} for kind, (a, b) in PAIRS.items()}
    comparisons.update(
        interaction={"far": 1, "far_donor": -1, "gap": -1, "gap_donor": 1},
        exact_drop={"high16": 1, "exact": -1},
        expanded_drop={"high16": 1, "gap": -1},
        far_drop={"high16": 1, "far": -1},
        near_vs_far={"far": 1, "gap": -1},
        donor_near_vs_far={"far_donor": 1, "gap_donor": -1},
    )
    metrics = {}
    for k in ARMS:
        v = [r["replaced"][k] for r in rows]
        metrics[k] = {
            "correct": sum(r["ok"][k] for r in rows),
            "changed": sum(x > 0 for x in v),
            "mean_replaced": float(np.mean(v)),
        }
    return {
        "n": len(rows),
        "videos": len({r["key"] for r in rows}),
        "metrics": metrics,
        "contrasts": {
            k: contrast(rows, t, primary and k in ("gap", "interaction"))
            for k, t in comparisons.items()
        },
    }


def report(root, scored):
    assert reader.sha(root / "design.json") == DESIGN
    p = read(root / "part-0/protocol.json")
    blocks = build(Path(p["curve"]), Path(p["series"]))
    rows = []
    for i, obj in enumerate(parts(blocks, read(root / "design.json")["parts"])):
        part = root / f"part-{i}"
        reader.clean.verify(part)
        assert reader.sha(part / "design.json") == DESIGN
        for name, x in obj.items():
            assert x == read(part / (name + ".json"))
        folder = part / "shards/s0"
        if scored:
            gate = read(folder / "gate.json")
            assert max(gate["prefix_delta"], gate["direct_delta"]) <= 0.05
            assert read(folder / "progress.json")["completed"] == len(obj["evaluation"])
        for key, qs in obj["cases"].items():
            for uid, q in qs.items():
                sel = q["selections"]
                checks = obj["checks"][uid]
                row = {
                    "key": key,
                    "uid": uid,
                    "clock": checks["clock"],
                    "masked": {k: len(v) for k, v in checks["mask"].items()},
                    "replaced": {
                        k: len(set(sel[b]) - set(sel[k]))
                        for pair in PAIRS.values()
                        for b, k in zip(PAIRS["base"], pair)
                    },
                }
                if scored:
                    y = obj["evaluation"][uid]["answer"]
                    result = read(folder / f"{uid}.json")
                    assert list(result) == ARMS
                    row["ok"] = {}
                    for arm, r in result.items():
                        assert (
                            r["times"] == sel[arm]
                            and r["image_tokens"] == 1344
                            and len(r["raw"]) == 4
                            and np.isfinite(r["raw"]).all()
                        )
                        if arm in PAIRS["base"]:
                            ref = obj["archived"][uid][arm]
                            np.testing.assert_allclose(
                                ref["raw"], r["raw"], atol=0.05, rtol=0
                            )
                            assert np.argmax(ref["raw"]) == np.argmax(r["raw"])
                        row["ok"][arm] = "ABCD"[np.argmax(r["raw"])] == y
                rows.append(row)
    assert len({r["uid"] for r in rows}) == len(rows) == 900
    changed = {k: sum(r["replaced"][k] > 0 for r in rows) for k in ARMS}
    assert [changed[k] for k in ("exact", "exact_donor", "gap", "gap_donor")] == [
        181,
        61,
        706,
        532,
    ]
    print(changed)
    out = {"at": reader.now(), "complete": scored, "changed": changed, "rows": rows}
    if scored:
        out.update(
            all=analyze(rows, True),
            clock=analyze([r for r in rows if r["clock"]]),
            no_clock=analyze([r for r in rows if not r["clock"]]),
        )
        print(out["all"])
    write(root / ("report.json" if scored else "selection.json"), out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--selection", action="store_true")
    a = p.parse_args()
    report(a.out.resolve(), not a.selection)
