"""Four-image reads from one sealed store using only its internal action and change metadata."""

import time, sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_asof import read, write, reader, inputs, Thumbs as AsOf
from script_core.twin_thumbs import Thumbs, COUNT, IDX
from script.run_twin_victim import metadata
from script.report_twin_ledger import normalized, paired
from script.check_twin_boundary import covers

DESIGN = "3e489e9887ef688c2193ea1965ccdee7f0bda954827966080968632727607927"
RULES = "UJLV"


def choose(s, rule):
    if not s.core.header[4]:
        raise ValueError("sealed only")
    full = [s.core.info(j)[0] for j in s.core.slots()]
    candidates = sorted(
        s.ordinal(j) for j in range(min(COUNT, s.header[1])) if s.ordinal(j) not in full
    )
    n = s.core.header[5]
    if len(candidates) < 2:
        raise ValueError("insufficient evidence")

    def jump(i):
        return s.core.at(i)[1] if i < n else 0

    def version(i):
        return i - s.core.at(i)[3] + 1

    def exit_jump(i):
        code = s.core.at(i)[2]
        return next((jump(j) for j in range(i + 1, n) if s.core.at(j)[2] != code), 0)

    if rule == "U":
        sel = [candidates[(q * len(candidates)) // 4] for q in [1, 3]]
    elif rule in ("J", "L"):
        sel = sorted(candidates, key=lambda i: -jump(i + int(rule == "L")))[:2]
    elif rule == "V":
        order = sorted(candidates, key=lambda i: -exit_jump(i))
        seen = {version(i) for i in full}
        sel = []
        for i in order:
            if version(i) not in seen:
                sel.append(i)
                seen.add(version(i))
                if len(sel) == 2:
                    break
        sel.extend([i for i in order if i not in sel][: 2 - len(sel)])
    else:
        raise ValueError("rule")
    return sorted(full + sel)


def decode(s, selected):
    slots = {s.ordinal(j): j for j in range(min(COUNT, s.header[1]))}
    raw = {m[0]: b for m, b in s.core.read()}
    assert len(set(selected)) == 4 and set(raw) <= set(selected)
    for i in selected:
        b = raw[i] if i in raw else s.buf(slots[i])[IDX.size :]
        width = 336 if i in raw else 56
        rgb = cv2.cvtColor(
            np.frombuffer(b, np.uint8).reshape(-1, width), cv2.COLOR_YUV2RGB_I420
        )
        assert rgb.shape == ((196, 336, 3) if i in raw else (32, 56, 3))


def main(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    asof, thumbs = [ROOT / cfg[a] for a in ["asof", "thumbs"]]
    assert (
        reader.sha(asof / "design.json") == cfg["asof_sha"]
        and reader.sha(thumbs / "report.json") == cfg["thumbs_sha"]
    )
    _, _, src = inputs(asof)
    data = {}
    costs = {a: [0.0, 0.0] for a in RULES}
    for path, arms, cls in [(asof, ["AW", "AE"], AsOf), (thumbs, ["AT", "AV"], Thumbs)]:
        for k, v in read(path / "records.json").items():
            for a in arms:
                f = path / "states" / f"{k}_{a}.bin"
                assert reader.sha(f) == v["hashes"][a]
                s = cls.restore(f.read_bytes())
                full = [s.core.info(j)[0] for j in s.core.slots()]
                extra = [s.ordinal(j) for j in range(min(COUNT, s.header[1]))]
                plans = dict(full=sorted(full), ceiling=sorted(set(full + extra)))
                for rule in RULES:
                    t = time.process_time()
                    picks = choose(s, rule)
                    t1 = time.process_time()
                    decode(s, picks)
                    costs[rule][0] += t1 - t
                    costs[rule][1] += time.process_time() - t1
                    plans[rule] = picks
                data.setdefault(k, {})[a] = {
                    r: [s.core.at(i)[0] for i in ids] for r, ids in plans.items()
                }
    assert len(data) == 284
    rows = []
    for u, q in metadata(src).items():
        ev = q["evidence_intervals"]
        if not ev:
            continue
        for a in ("AW", "AE", "AT", "AV"):
            row = dict(uid=u, task=q["task"], stem=normalized(q), arm=a)
            for rule in [*RULES, "full", "ceiling"]:
                row[rule] = (
                    sum(covers(data[u + "_" + b][a][rule], ev[b]) for b in "AB") / 2
                )
            assert all(row["full"] <= row[r] <= row["ceiling"] for r in RULES)
            rows.append(row)
    stats = {}
    for task in ["HSR", "EOR"]:
        stats[task] = {}
        for a in ["AW", "AE", "AT", "AV"]:
            group = [r for r in rows if r["arm"] == a and r["task"] == task]
            assert len(group) == (68 if task == "HSR" else 55)
            totals = {
                r: int(sum(x[r] for x in group) * 2)
                for r in ["full", *RULES, "ceiling"]
            }
            tests = {
                r: paired([x["stem"] for x in group], [x["V"] - x[r] for x in group])
                for r in "UJL"
            }
            stats[task][a] = dict(totals=totals, tests=tests)
            print(task, a, totals, {r: round(t["sign_p"], 4) for r, t in tests.items()})
    passed = all(
        t["ci95"][0] > 0 and t["sign_p"] < 0.05
        for t in [stats["EOR"]["AW"]["tests"][a] for a in "UJ"]
    )
    write(
        root / "report.json",
        dict(
            at=reader.now(),
            design=DESIGN,
            complete=True,
            passed=passed,
            stats=stats,
            costs=costs,
            rows=rows,
            views=data,
        ),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
