"""Test the organization of annotated event streams independently of perception."""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.collect_structured import DESIGN, read, reader, write
from script.report_mid_ties import inference
from script_core.structured_events import POLICIES, SIZE, Table, code


class Posterior:
    def __init__(self, rows):
        words = defaultdict(Counter)
        total = Counter()
        for r in rows:
            total[r["label"]] += 1
            words[code(r["verb"])][r["label"]] += 1
        self.labels = sorted(total)

        def vector(c):
            return np.array([c[k] for k in self.labels], float)

        self.prior = vector(total) / total.total()
        self.dist = {
            w: (vector(c) + self.prior) / (c.total() + 1) for w, c in words.items()
        }

    def predict(self, w):
        return self.labels[self.dist.get(w, self.prior).argmax()]

    def distance(self, x, y):
        return float(
            abs(self.dist.get(x, self.prior) - self.dist.get(y, self.prior)).sum() / 2
        )


def replay(events, model):
    banks = {m: Table() for m in POLICIES}
    audits = {}
    committed = Counter()
    pending = defaultdict(Counter)
    queries = []
    evictions = initial = 0
    for n, r in enumerate(events, 1):
        key, word = code(r["noun"]), code(r["verb"])
        states = set()
        for m, table in banks.items():
            number, phase, commit, evicted = table.push(
                key, word, r["time"], m, model.distance
            )
            states.add((number, phase, evicted))
            committed[m] += int(commit)
            assert number == n and table.at(key) == (n, r["time"], word)
            if not n % 31:
                banks[m] = Table(table.data)
            if commit and phase:
                pending[key][m] += 1
        assert len(states) == 1
        evictions += int(evicted)
        if not phase:
            audits[key] = []
            initial += 1
            pending[key].clear()
            continue
        audits[key].append(n)
        if phase != 4:
            continue
        assert len(audits[key]) == 4 and all(pending[key][m] == 1 for m in POLICIES)
        for j in audits[key][:-1]:
            target = events[j - 1]
            w = code(target["verb"])
            entry = {
                "at": j,
                "stop": n,
                "same_uid": target["uid"],
                "label": target["label"],
                "observed_verb": target["verb"],
                "current_map": int(model.predict(w) == target["label"]),
            }
            for m, table in banks.items():
                ref = table.at(key, j)
                assert ref is None or (
                    ref[0] <= j
                    and events[ref[0] - 1]["noun"] == r["noun"]
                    and ref[2] == code(events[ref[0] - 1]["verb"])
                )
                entry[m] = int(
                    ref is not None and model.predict(ref[2]) == target["label"]
                )
                entry[m + "_exact"] = int(ref is not None and ref[2] == w)
            queries.append(entry)
        audits[key].clear()
        pending[key].clear()
    return queries, {
        "events": len(events),
        "initial": initial,
        "completed": len(queries) // 3,
        "evictions": evictions,
        "writes": dict(committed),
    }


def pool(groups):
    total = Counter()
    writes = Counter()
    for v in groups:
        for k in ("events", "initial", "completed", "evictions"):
            total[k] += v[k]
        writes.update(v["writes"])
    return {
        **total,
        "writes": dict(writes),
        "tail_writes": {
            m: v - total["initial"] - total["completed"] for m, v in writes.items()
        },
    }


def counts(rows):
    return {
        m: sum(v[m] for v in rows)
        for m in ("current_map", *POLICIES, *(m + "_exact" for m in POLICIES))
    }


def summary(rows, selected):
    keys = [r["video"] for r in rows]
    tests = {}
    for other in (selected, "verb", "phase4"):
        for field in ("", "_exact"):
            tests[other + field] = inference(
                keys, np.array([r["adaptive" + field] - r[other + field] for r in rows])
            )
    return {
        "queries": len(rows),
        "parents": len(set(keys)),
        "counts": counts(rows),
        "tests": tests,
    }


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    h = read(root / "manifest.json")["sha"]
    assert reader.sha(root / "events.json") == h
    data = read(root / "events.json")
    for field in ["noun", "verb"]:
        s = {r[field] for v in data.values() for r in v["events"]}
        assert len(set(map(code, s))) == len(s)
    model = Posterior(
        r for v in data.values() if v["split"] == "train" for r in v["events"]
    )
    stats = {}
    for part in ("train", "fresh", "known"):
        logs = []
        rows = []
        for key, v in data.items():
            if v["split"] != part:
                continue
            events = v["events"]
            out, log = replay(events, model)
            logs.append(log)
            duration = (events[-1]["time"] - events[0]["time"]) / 30
            rows.extend(dict(r, video=key, span=duration) for r in out)
        if part == "train":
            c = counts(rows)
            selected = max(POLICIES[:4], key=c.get)
            stats[part] = {"counts": c, "queries": len(rows)}
            write(
                root / "fit.json",
                {
                    "labels": model.labels,
                    "prior": model.prior.tolist(),
                    "vectors": {str(k): v.tolist() for k, v in model.dist.items()},
                    "selected": selected,
                    "training": stats[part],
                },
            )
        else:
            stats[part] = summary(rows, selected)
            if part == "fresh":
                for tag, subset in [
                    ("long", [r for r in rows if r["span"] >= 600]),
                    ("exact_uid", [r for r in rows if r["same_uid"]]),
                ]:
                    stats[tag] = summary(subset, selected)
            write(root / (part + "_queries.json"), rows)
        stats[part]["cost"] = pool(logs)
        print(part, selected, stats[part]["queries"], stats[part]["counts"], flush=True)
    test = stats["fresh"]["tests"][selected]
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "design": DESIGN,
            "events": h,
            "fit": reader.sha(root / "fit.json"),
            "bytes": SIZE,
            "selected": selected,
            "stats": stats,
            "complete": True,
            "passed": test["p"] < 0.05 and test["ci"][0] > 0,
        },
    )
    print(test, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
