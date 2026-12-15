"""Compare retrieval lists and query batch costs without using reader outputs."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_key8 import Key8, read, reader, top16, write
from script_core.online_retention import spread


def run(root):
    reader.clean.verify(root)
    spec = read(root / "protocol.json")
    folder = root / "shards/s0"
    assert read(root / "report.json")["complete"]
    builds = read(folder / "builds.json")
    oldroot = Path(spec["source"])
    queries = read(root / "queries.json")
    counts = np.zeros(max(x["n"] for x in builds.values()) + 1, dtype=int)
    for n in range(1, len(counts)):
        counts[n] = counts[n - 1] + int(n - 1 in spread(n, 192))
    costs = {}
    rows = []
    for part in sorted(oldroot.glob("part-*")):
        reader.clean.verify(part)
        labels = read(part / "evaluation.json")
        for key, src in read(part / "sources.json").items():
            src = Path(src)
            video = read(src / "sources.json")[key]
            series = Path(read(src / "protocol.json")["source"])
            f = series / "qa" / src.name / "shards/s0" / (key + ".retrieval.json")
            assert reader.sha(f) == video["score_sha"]
            original = read(f)
            compact = read(part / "shards/s0" / (key + ".retrieval.json"))
            indexed = read(folder / (key + ".json"))
            bank = folder / (key + ".key8")
            assert reader.sha(bank) == builds[key]["sha"]
            x = Key8.restore(bank.read_bytes())
            times = x.times()
            assert (
                x.n == builds[key]["n"]
                and times
                == video["grids"]["k192"]
                == compact["times"]
                == indexed["times"]
            )
            assert (
                original["uids"]
                == compact["uids"]
                == indexed["uids"]
                == list(queries[key])
            )
            values = {
                "original": original["scores"],
                "scan5461": compact["scores"],
                "key8": indexed["key8"],
                "rescan4693": indexed["rescan4693"],
            }
            accepted = int(counts[x.n])
            costs[key] = {
                "admissions": accepted,
                "questions": len(original["uids"]),
                "min_batches_to_save": accepted // 192 + 1,
            }
            for i, uid in enumerate(original["uids"]):
                b = labels[uid]["bounds"]
                row = {"key": key, "uid": uid, "metrics": {}}
                ref = np.asarray(values["original"][i])
                target = set(top16(times, ref, range(192)))
                for a, v in values.items():
                    s = np.asarray(v[i])
                    selected = set(top16(times, s, range(192)))
                    score = {
                        "overlap": len(selected & target),
                        "max_drift": float(np.max(abs(s - ref))),
                        "mean_drift": float(np.mean(abs(s - ref))),
                    }
                    if b and 1 <= b[1] - b[0] <= 60:
                        score["hit"] = any(b[0] <= t < b[1] for t in selected)
                    row["metrics"][a] = score
                rows.append(row)
    assert len({r["uid"] for r in rows}) == len(rows) == 1274 and len(costs) == 83
    metrics = {}
    for a in values:
        z = [r["metrics"][a] for r in rows]
        assert sum("hit" in x for x in z) == 900
        metrics[a] = {
            "same": sum(x["overlap"] == 16 for x in z),
            "mean_shared": float(np.mean([x["overlap"] for x in z])),
            "mean_abs_change": float(np.mean([x["mean_drift"] for x in z])),
            "max_abs_change": max(x["max_drift"] for x in z),
            "short_hits": sum(x.get("hit", False) for x in z),
        }
    total = sum(x["admissions"] for x in costs.values())
    assert total == read(root / "report.json")["logical_admissions"]
    payback = [x["min_batches_to_save"] for x in costs.values()]
    summary = {
        "online_key_encodes": total,
        "end_once": len(costs) * 192,
        "independent_scans": len(rows) * 192,
        "payback_min_median_max": np.percentile(payback, [0, 50, 100]).tolist(),
        "favorable_individual": sum(
            x["questions"] >= x["min_batches_to_save"] for x in costs.values()
        ),
    }
    print(metrics, summary)
    return {
        "at": reader.now(),
        "metrics": metrics,
        "cost": summary,
        "per_video": costs,
        "rows": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args().out.resolve()
    write(out / "retrieval_audit.json", run(out))
