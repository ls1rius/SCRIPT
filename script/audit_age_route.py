"""Fit on age labels only, then replay a single frozen readout per query."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_recent_replica import exact
from script.read_jitter import HEADER, RecentKey8, read, reader, write
from script.report_reference_mask import contrast
from script_core.age_route import features, probability, route
from script_core.local_read import select

DESIGN = "3c7dd14c3bf8d219a41d6e667b1bffa157011214a6facbd251dd93b277bc6d40"


def records(base):
    for path in sorted(base.glob("**/gpu-32/shards/s0/*.json")):
        rec = read(path)
        if "rows" not in rec:
            continue
        assert read(path.parents[2] / "control/queue_status.json")["state"] == "complete"
        for uid, rows in rec["rows"].items():
            for phase, data in rows.items():
                f = path.parent / path.stem / (str(data["n"]) + ".bin")
                assert reader.sha(f) == rec["hashes"][f.name]
                bank = RecentKey8.restore(f.read_bytes(), 32)
                assert bank.n == data["n"] and not bank.pending
                times = [HEADER.unpack_from(v)[0] / 1000 for v in bank.entries.values()]
                arms = select(times, data["scores"])
                assert arms["global"] == data["times"]
                yield path.stem, uid, phase, data["scores"], arms


def fit(bases):
    data = [(k, u, p, s) for base in bases for k, u, p, s, _ in records(base)]
    phases = Counter(p for _, _, p, _ in data)
    assert phases == {"E30": 275, "M60": 164, "L600": 275}
    assert len({(u, p) for _, u, p, _ in data}) == 714
    return train(data)


def train(data):
    phases = Counter(p for _, _, p, _ in data)
    assert set(phases) == {"E30", "M60", "L600"}
    x = [features(s) for _, _, _, s in data]
    y = [p == "E30" for _, _, p, _ in data]
    w = [len(data) / (3 * phases[p]) for _, _, p, _ in data]
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=1.0, solver="lbfgs", tol=1e-10, max_iter=1000).fit(
        scaler.transform(x), y, sample_weight=w
    )
    weight = model.coef_[0] / scaler.scale_
    params = {
        "weight": weight.tolist(),
        "bias": float(model.intercept_[0] - weight @ scaler.mean_),
    }
    assert np.allclose(
        [probability(s, params) for _, _, _, s in data],
        model.predict_proba(scaler.transform(x))[:, 1],
        rtol=0,
        atol=1e-12,
    )
    return params, {k for k, _, _, _ in data}, {u for _, u, _, _ in data}


def tab(rows):
    summary = {
        "n": len(rows),
        "uniform_calls": sum(r["choice"] == "uniform" for r in rows),
    }
    for field in ["ok", "hits", "credit"]:
        summary[field] = {a: sum(r[field][a] for r in rows) for a in rows[0][field]}
    summary["against"] = {}
    for a in ["W32", "W8"]:
        z = contrast(rows, {"route": 1, a: -1})
        diffs = Counter()
        for r in rows:
            diffs[r["key"]] += r["ok"]["route"] - r["ok"][a]
        assert z["video_sign_flip_p"] == exact(list(diffs.values()))
        summary["against"][a] = z
    return summary


def evaluate(out):
    assert reader.sha(out / "design.json") == DESIGN
    plan = read(out / "design.json")
    params, keys, uids = fit([ROOT / d for d in plan["fit"]])
    write(out / "model.json", params)
    base = ROOT / plan["test"]
    predictions = []
    for k, u, p, s, arms in records(base):
        assert k not in keys and u not in uids
        predictions.append(
            {
                "key": k,
                "uid": u,
                "phase": p,
                "prob": probability(s, params),
                "choice": route(s, params),
                "global": arms["global"],
                "uniform": arms["uniform"],
            }
        )
    assert len(predictions) == len({(r["uid"], r["phase"]) for r in predictions}) == 843
    write(out / "choices.json", predictions)
    old = {r["uid"]: r for r in read(base / "report.json")["rows"]}
    rows = []
    for rec in predictions:
        p = rec["phase"]
        x = old[rec["uid"]]
        assert x["key"] == rec["key"]
        assert (
            x["times"][p + "_W32"] == rec["global"]
            and x["times"][p + "_uniform"] == rec["uniform"]
        )
        row = {a: rec[a] for a in ["key", "uid", "phase", "prob", "choice"]}
        for field in ["ok", "hits", "credit"]:
            z = {a: x[field][p + "_" + a] for a in ["W32", "W8", "uniform"]}
            z["route"] = z[rec["choice"]]
            z["true_age"] = z["uniform"] if p == "R0" else z["W32"]
            if field == "ok":
                z["oracle"] = max(z["uniform"], z["W32"])
            row[field] = z
        rows.append(row)
    y = [r["phase"] == "R0" for r in rows]
    pred = [r["prob"] for r in rows]
    result = {
        "complete": True,
        "at": reader.now(),
        "fit": {"questions": len(uids), "videos": len(keys)},
        "auc": float(roc_auc_score(y, pred)),
        "all": tab(rows),
        "groups": {
            p: tab([r for r in rows if r["phase"] == p]) for p in ["R0", "R32", "R568"]
        },
    }
    write(out / "report.json", {**result, "rows": rows})
    print(params, result["auc"])
    for a, r in [("all", result["all"]), *result["groups"].items()]:
        print(
            a,
            r["uniform_calls"],
            r["ok"],
            r["hits"],
            r["against"]["W32"]["ci_pp"],
            r["against"]["W32"]["video_sign_flip_p"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    evaluate(p.parse_args().out.resolve())
