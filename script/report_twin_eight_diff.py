"""Contrast chronological minus reversed internal images, with offline binary diagnostics."""

from pathlib import Path
import sys, math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_twin_capacity_order import check, read, reader, write, normalized
from script.audit_twin_scale import HASH, paired
from script.check_twin_orientation import independent, rules
from script.report_twin_orientation import inputs
from script.audit_lv_answers import verify

DESIGN = "25b4b4504abc44e887c107690e751118cf9c1585174bc7cd4a3ea52afed60f1b"


def measure(q, sides):
    gold = [ord(q["answer_" + b]) - 65 for b in "ab"]
    assert gold[0] != gold[1]
    row = {}
    for name, vals in zip(
        ["N", "B", "D", "S"],
        [
            sides[:, 0],
            sides[:, 1],
            sides[:, 0] - sides[:, 1],
            sides[:, 0] + sides[:, 1],
        ],
    ):
        a, b = [rules(v, g) for v, g in zip(vals, gold)]
        wins = vals == vals.max(axis=1, keepdims=True)
        correct = wins[np.arange(2), gold]
        item = dict(
            pair=float(np.mean(a * b)),
            single=float(np.mean(a + b)),
            strict=int(correct.all() and wins.sum() == 2),
            tie=int(wins.sum() > 2),
        )
        if vals.shape[1] == 2:
            margin = vals[np.arange(2), gold] - vals[np.arange(2), gold[::-1]]
            scale = 512 if name in ["N", "B"] else 1024
            item.update(
                separation=int(margin.sum()) / scale,
                bias=int(abs(margin[0] - margin[1])) / scale,
                same=float(np.mean(a != b)),
                inverted=float(np.mean((1 - a) * (1 - b))),
            )
            assert item["strict"] == int(item["separation"] > item["bias"])
            assert item["pair"] + item["same"] + item["inverted"] == 1.0
        row[name] = item
    return row


def cross(rows):
    if not rows:
        return {}
    info = {}
    for a in "ND":
        info[a] = {
            k: math.fsum(r[a][k] for r in rows)
            for k in ["strict", "pair", "same", "inverted", "single"]
        }
        info[a].update(
            {k: float(np.mean([r[a][k] for r in rows])) for k in ["separation", "bias"]}
        )
    cells = {
        a + b: sum(r[a]["separation"] > r[b]["bias"] for r in rows)
        for a in "ND"
        for b in "ND"
    }
    sep = (cells["DN"] - cells["NN"] + cells["DD"] - cells["ND"]) / 2
    return dict(
        n=len(rows),
        scores=info,
        cells=cells,
        separation_effect=sep,
        bias_effect=cells["DD"] - cells["NN"] - sep,
    )


def stats(rows):
    stems = [r["stem"] for r in rows]
    totals = {
        a: {
            k: math.fsum(r[a][k] for r in rows)
            for k in ["strict", "pair", "single", "tie"]
        }
        for a in "NBDS"
    }
    tests = {}
    for a in ["N", "S"]:
        delta = np.array([r["D"]["pair"] - r[a]["pair"] for r in rows])
        v = paired(stems, delta)
        ints = np.rint(720 * delta).astype(int)
        div = math.gcd(720, *map(int, ints))
        verify(
            stems,
            ints // div,
            720 // div,
            dict(
                p=v["sign_p"], net=int(ints.sum()) / 720, ci=np.array(v["ci95"]) * 100
            ),
        )
        tests[a] = v
    return dict(
        n=len(rows),
        stems=len(set(stems)),
        totals=totals,
        tests=tests,
        binary=cross([r for r in rows if r["binary"]]),
        passed=all(t["ci95"][0] > 0 and t["sign_p"] < 0.05 for t in tests.values()),
    )


def summarize(rows, excluded):
    groups = {
        "all": rows,
        "outside": [r for r in rows if r["stem"] not in excluded],
        "binary": [r for r in rows if r["binary"]],
        "multi": [r for r in rows if not r["binary"]],
    }
    for task in sorted({r["task"] for r in rows}):
        part = [r for r in rows if r["task"] == task]
        groups[task] = part
        if task == "EOR":
            groups["EOR2"] = [r for r in part if r["binary"]]
            groups["EORmore"] = [r for r in part if not r["binary"]]
    return {
        name: stats(part)
        for name, part in groups.items()
        if len(set(r["stem"] for r in part)) >= 2
    }


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    old = ROOT / cfg["focus"]
    assert reader.sha(old / "report.json") == cfg["focus_sha"]
    focus, meta, _ = inputs(old)
    ref = read(old / "report.json")
    excluded = {r["stem"] for r in ref["rows"]}
    rows = {"2": []}
    digests = {}
    for r in ref["rows"]:
        uid = r["uid"]
        q = meta[uid]
        sides = []
        for b in "AB":
            k = uid + "_" + b
            p = focus / "7b/shards/s0" / (k + ".json")
            assert reader.sha(p) == ref["scores"][k]
            v = read(p)
            sides.append([independent(v[a]["raw"]) for a in "PB"])
        out = measure(q, np.array(sides))
        assert (
            out["D"]["pair"] == r["both"]["anti"] and out["N"]["pair"] == r["both"]["P"]
        )
        rows["2"].append(
            dict(
                uid=uid,
                task=q["task"],
                stem=normalized(q),
                binary=len(q["options"]) == 2,
                **out
            )
        )
    src = ROOT / cfg["source"]
    for mode, sha in HASH.items():
        cases, groups, data = check(src, mode)
        assert reader.sha(src / (mode + "_report.json")) == sha
        prev = read(src / (mode + "_report.json"))
        d = src / mode
        assert (
            prev["complete"]
            and read(d / "control/queue_status.json")["state"] == "complete"
        )
        for arm in "EA":
            rows[mode + arm] = []
        for r in prev["rows"]:
            uid = r["uid"]
            q = data[uid]
            assert normalized(q) == r["stem"]
            views = []
            for b in "AB":
                k = uid + "_" + b
                p = d / "shards/s0" / (k + ".json")
                digests[mode + k] = reader.sha(p)
                v = read(p)
                assert len({x["tokens"] for x in v.values()}) == 1 and all(
                    x["image_tokens"] == 672 for x in v.values()
                )
                for arm in "EA":
                    order = cases[k]["arms"][arm + "N"]
                    assert (
                        cases[k]["arms"][arm + "B"]
                        == order[:1] + order[-2:0:-1] + order[-1:]
                    )
                views.append(v)
            for arm in "EA":
                sides = np.array(
                    [[independent(x[arm + a]["raw"]) for a in "NB"] for x in views]
                )
                out = measure(q, sides)
                assert all(
                    abs(out[a]["pair"] - r[arm + a]["common_rule"]) < 1e-10
                    for a in "NB"
                )
                rows[mode + arm].append(
                    dict(
                        uid=uid,
                        task=q["task"],
                        stem=r["stem"],
                        binary=len(q["options"]) == 2,
                        **out
                    )
                )
    summary = {k: summarize(v, excluded) for k, v in rows.items()}
    for k, v in summary.items():
        for group in ["EOR", "outside", "all"]:
            if group not in v:
                continue
            g = v[group]
            print(
                k,
                group,
                g["n"],
                [round(g["totals"][a]["pair"], 3) for a in "NDS"],
                [round(t["sign_p"], 5) for t in g["tests"].values()],
                g["passed"],
            )
    write(
        root / "report.json",
        dict(
            complete=True,
            design=DESIGN,
            passed=all(summary[k]["EOR"]["passed"] for k in rows if k != "2"),
            summary=summary,
            rows=rows,
            digests=digests,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
