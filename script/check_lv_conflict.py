"""Rebuild predicted values from raw field codes, then score fixed predictions at four horizons."""

import sys
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_mini import Mini, COUNT, read, write, reader
from script.report_mid_ties import inference
from script.audit_lv_answers import verify


def replay(records, j):
    seen = []
    held = 0
    for i, r in enumerate(records):
        raw = r["raw"].tolist()
        code = raw[j]
        reset = i == 0 or r["delta"] > 192 or prev[:2] != raw[:2]
        assert reset == bool(r["reset"])
        if reset:
            seen = []
            held = 0
        if seen and seen[-1] == code:
            held = code
        assert held == r["state"][j]
        if held and held != code:
            score = sum(int(x == held) - int(x == code) for x in seen)
            yield dict(
                i=i,
                A=held,
                B=code,
                C=held if score > 1 else code,
                J=held if seen == [held] * 3 else code,
            )
        seen = (seen + [code])[-3:]
        prev = raw


def main(root):
    assert (
        reader.sha(root / "followup.json")
        == "262d052bed7913c7c4cdd1697d17da6a12634bc74b0ec8007b473721c4d0871f"
    )
    assert reader.sha(root / "report.json") == read(root / "followup.json")["prior"]
    d = read(root / "report.json")
    mini = ROOT / read(root / "design.json")["mini"]
    ref = {(r["key"], r["field"], r["i"]): r for r in d["rows"]}
    changes = Counter()
    rows = []
    checked = 0
    for k, v in read(mini / "metrics.json").items():
        p = mini / "states" / k
        assert reader.sha(p) == v["sha"]
        s = Mini.restore(p.read_bytes())
        rec = s.records()
        for j, field in enumerate(s.words()):
            items = [a for a in replay(rec, j) if a["i"] + 1 < len(rec)]
            mask = np.array([a["B"] == a["C"] for a in items])
            shifted = np.roll(mask, len(mask) // 2)
            assert shifted.sum() == mask.sum()
            for a, b in zip(items, shifted):
                i = a["i"]
                r = ref[k, field, i]
                assert all(r[x] == a[x] for x in "ABC")
                a["X"] = a["B"] if b else a["A"]
                for arm in "ABCXJ":
                    changes[arm] += int(a[arm] == a["B"])
                target = {
                    str(h): int(rec["raw"][i + h, j])
                    for h in (1, 2, 4, 8)
                    if i + h < len(rec)
                }
                assert target["1"] == r["next"]
                rows.append(dict(**a, field=field, key=k, target=target))
                checked += 1
    assert checked == len(ref) == len(d["rows"])
    stats = {}
    for h in ("1", "2", "4", "8", "1_nonzero"):
        t = h[0]
        part = [
            r for r in rows if t in r["target"] and (h != "1_nonzero" or r["B"] != 0)
        ]
        keys = [r["key"] for r in part]
        correct = {
            a: np.array([int(r[a] == r["target"][t]) for r in part]) for a in "ABCXJ"
        }
        tests = {}
        for a in "ABXJ":
            delta = correct["C"] - correct[a]
            tests[a] = inference(keys, delta)
            if h == "1" and a in "AB":
                verify(keys, delta, 1, d["groups"]["all"]["tests"][a])
        totals = {a: int(x.sum()) for a, x in correct.items()}
        stats[h] = dict(n=len(part), totals=totals, tests=tests)
        print(h, len(part), totals, {a: round(z["p"], 5) for a, z in tests.items()})
    passed = all(
        z["ci"][0] > 0 and z["p"] < 0.05
        for z in [
            stats[h]["tests"][a]
            for h, arms in [("1", "XJ"), ("4", "ABX")]
            for a in arms
        ]
    )
    print(changes, passed)
    write(
        root / "followup_report.json",
        dict(verified=checked, changes=dict(changes), passed=passed, stats=stats),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
