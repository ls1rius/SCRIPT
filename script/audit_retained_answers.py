"""Follow extra windows from the write event to retrieval and paired QA changes."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_retention_gain import attribute
from script.report_long_memory import compare
from script.run_online_pilot import read, reader, write
from script_core.evidence_age import sites


def panel(r, result, answer):
    label = "ABCD".index(answer)
    ok = {}
    shown = {}
    pred = {}
    logp = {}
    times = {}
    lo, hi = r["bounds"]
    for m in (16, 64, 192):
        arm = f"k{m}"
        data = result[arm]
        v = np.array(data["raw"], dtype=float)
        t = data["times"]
        assert len(t) == 16 and data["image_tokens"] == 1344 and t == sorted(set(t))
        times[m] = {int(s) for s in t}
        assert len(times[m]) == 16 and times[m] <= set(sites(r["seconds"], m))
        assert v.shape == (4,) and np.isfinite(v).all()
        pred[arm] = int(v.argmax())
        ok[arm] = pred[arm] == label
        logp[arm] = float(v[label] - np.logaddexp.reduce(v))
        shown[arm] = any(lo <= s < hi for s in t)
        if shown[arm] and not r["trace"][str(m)]["at_query"]:
            raise ValueError("a displayed frame has never been stored")
    captures = set(sites(hi, 64)) & set(range(lo, hi))
    return {
        "uid": r["uid"],
        "key": r["key"],
        "ok": ok,
        "shown": shown,
        "logp": logp,
        "pred": pred,
        "class": attribute(r, 64, 192, None),
        "age_group": r["group"],
        "same_shown": bool(times[192] & captures),
        "shared_frames": len(times[64] & times[192]),
    }


def summary(rows):
    if not rows:
        return {"n": 0}
    a, b = "k192", "k64"
    v = compare(a, b, rows)
    v.update(
        shown=sum(x["shown"][a] for x in rows),
        shown_old=sum(x["shown"][b] for x in rows),
        shown_same=sum(x["same_shown"] for x in rows),
        correct={k: sum(x["ok"][k] for x in rows) for k in ["k16", b, a]},
        changed=sum(x["pred"][a] != x["pred"][b] for x in rows),
        shared=float(np.mean([x["shared_frames"] for x in rows])),
        mean_delta_logp=float(np.mean([x["logp"][a] - x["logp"][b] for x in rows])),
    )
    return v


def run(path, roots, part):
    if part == "test":
        final = read(roots[0] / "test_report.json")
        assert final["complete"] and final["all"]["questions"] == 1274
        roots = sorted(
            p.parent for p in (roots[0] / "test").glob("batch-*/report.json")
        )
    gold = {}
    for d in roots:
        reader.clean.verify(d)
        assert read(d / "report.json")["complete"]
        for uid, x in read(d / "evaluation.json").items():
            assert uid not in gold
            gold[uid] = (d, x)
    assert len(gold) == {"dev": 181, "test": 1274}[part]
    rows = []
    for r in read(path / "storage.json")["rows"]:
        uid = r["uid"]
        if uid not in gold or r["width"] > 60:
            continue
        root, x = gold[uid]
        assert x["video"] == r["key"] and x["bounds"] == r["bounds"]
        output = read(root / "shards/s0" / f"{uid}.json")
        rows.append(panel(r, output, x["answer"]))
    assert len(rows) == len({r["uid"] for r in rows}) == {"dev": 181, "test": 900}[part]
    classes = {
        k: summary([r for r in rows if r["class"] == k])
        for k in sorted({r["class"] for r in rows})
    }
    added = [r for r in rows if r["class"] in ["preserved", "new_capture"]]
    assert all(not r["shown"]["k64"] for r in added)
    result = {
        "at": reader.now(),
        "all": summary(rows),
        "classes": classes,
        "added": summary(added),
        "added_shown": summary([r for r in added if r["shown"]["k192"]]),
        "added_unread": summary([r for r in added if not r["shown"]["k192"]]),
        "same_image_shown": summary([r for r in added if r["same_shown"]]),
        "rows": rows,
    }
    assert sum(v["net"] for v in classes.values()) == result["all"]["net"]
    write(path / ("answers_" + part + ".json"), result)
    for k, x in classes.items():
        print(
            k,
            x["n"],
            x["shown"],
            x["shown_same"],
            x["correct"],
            x["gains"],
            x["losses"],
            round(x["mean_delta_logp"], 3),
        )
    print("added", result["added"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--study", required=True, type=Path)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--part", choices=["dev", "test"], required=True)
    a = p.parse_args()
    run(a.study, [a.root], a.part)
