"""Exhaustive tie-priority validation and coverage/decision transitions on closed runs."""

from pathlib import Path
import sys, itertools
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_edge import source, read, write, reader, metadata, DESIGN as EDGE
from script.run_twin_focus import sources, DESIGN as FOCUS
from script.run_twin_victim import sources as victim_sources, DESIGN as VICTIM
from script.report_twin_ledger import normalized


def flip(weights):
    dist = Counter({0: 1})
    for x in weights:
        if not x:
            continue
        nxt = Counter()
        for total, count in dist.items():
            nxt[total + x] += count
            nxt[total - x] += count
        dist = nxt
    return sum(v for k, v in dist.items() if abs(k) >= abs(sum(weights))) / sum(
        dist.values()
    )


def run(root):
    d = root / "7b"
    assert read(d / "control/queue_status.json")["state"] == "complete"
    reader.clean.verify(d)
    report = read(root / "report.json")
    digest = reader.sha(root / "design.json")
    assert report["complete"] and digest in (EDGE, FOCUS, VICTIM)
    if digest == EDGE:
        meta = metadata(source(root))
        arms = "PDF"
    elif digest == VICTIM:
        _, src = victim_sources(root)
        meta = metadata(src)
        arms = "PTR"
    else:
        _, meta = sources(root)
        arms = "PDURB"
    cases = read(d / "cases.json")
    raw = d / "shards/s0"
    assert {p.stem for p in raw.glob("twinpast_*.json")} == set(cases)
    rows = {r["uid"]: r for r in report["rows"]}
    assert len(rows) == 142 and set(rows) == set(meta)
    stats = {}
    for task in ("HSR", "EOR"):
        ties = Counter()
        branch = Counter()
        votes = {a: [] for a in arms}
        coverage = []
        stems = []
        for uid, q in meta.items():
            if q["task"] != task:
                continue
            stems.append(normalized(q))
            r = rows[uid]
            assert r["stem"] == stems[-1]
            by_arm = {a: [] for a in arms}
            matches = {a: [] for a in arms}
            for b in "AB":
                k = uid + "_" + b
                c = cases[k]
                s = read(raw / (k + ".json"))
                y = "ABCDEF".index(q["answer_" + b.lower()])
                for a in arms:
                    v = s[a]["raw"]
                    top = {i for i, x in enumerate(v) if x == max(v)}
                    ties[a] += int(len(top) > 1)
                    branch[a] += int(y in top) / len(top)
                    by_arm[a].append((y, top))
                    if q["evidence_intervals"]:
                        times = [c["times"][i] for i in c["arms"][a]]
                        matches[a].append(
                            all(
                                any(lo <= t <= hi for t in times)
                                for lo, hi in q["evidence_intervals"][b]
                            )
                        )
            for a in arms:
                v = np.array(
                    [
                        int(
                            all(
                                next(i for i in p if i in top) == y
                                for y, top in by_arm[a]
                            )
                        )
                        for p in itertools.permutations(range(6))
                    ]
                )
                assert abs(v.mean() - r["correct"][a]) < 1e-12
                votes[a].append(v)
                if matches[a]:
                    assert r["coverage"][a] == np.mean(matches[a])
            coverage.append({a: all(x) if x else None for a, x in matches.items()})
        summary = {}
        tests = {}
        for a in arms:
            scores = np.stack(votes[a])
            per_rule = scores.sum(axis=0)
            correct = float(per_rule.mean())
            assert abs(correct - report["stats"][task]["correct"]["totals"][a]) < 1e-9
            assert (
                abs(branch[a] / 2 - report["stats"][task]["individual"]["totals"][a])
                < 1e-9
            )
            conditional = {}
            for flag in (True, False, None):
                mask = [i for i, c in enumerate(coverage) if c[a] is flag]
                conditional[str(flag)] = dict(
                    n=len(mask), correct=float(scores[mask].sum() / 720)
                )
            summary[a] = dict(
                correct=correct,
                branch=branch[a],
                ties=ties[a],
                both_covered=conditional,
            )
            if a == "P":
                continue
            diff = np.stack(votes["P"]) - scores
            groups = Counter()
            for stem, z in zip(stems, diff.sum(axis=1)):
                groups[stem] += int(z)
            p = flip(list(groups.values()))
            assert (
                abs(report["stats"][task]["correct"]["tests"][a]["sign_p"] - p) < 1e-12
            )
            tests[a] = dict(
                p=p,
                tie_range=[int(diff.sum(axis=0).min()), int(diff.sum(axis=0).max())],
                gains=float(np.maximum(diff, 0).sum() / 720),
                losses=float(np.maximum(-diff, 0).sum() / 720),
            )
        stats[task] = dict(arms=summary, tests=tests)
        print(
            task,
            [(a, v["correct"], v["branch"], v["ties"]) for a, v in summary.items()],
            tests,
        )
    write(
        root / "independent.json",
        dict(at=reader.now(), report=reader.sha(root / "report.json"), stats=stats),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
