"""Cross-check backward as-of queries with a chronological state machine."""

import sys, time
from pathlib import Path
from collections import Counter, deque
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_mini import Mini, COUNT, read, write, reader, HEADER
from script_core.lv_conflict import inspect_field
from script.report_mid_ties import inference

DESIGN = "d02c7a647d3232f6f69eab8067de6c8d289625651974789a0cf934d5551433ea"


class Guard:
    def __init__(self, s):
        self.s = s
        self.words = s.words
        self.ordinal = s.ordinal
        self.header = s.header

    def at(self, i):
        assert i <= self.limit
        return self.s.at(i)


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    mini = ROOT / cfg["mini"]
    assert reader.sha(mini / "metrics.json") == cfg["metrics_sha"]
    rows = []
    checked = terminal = 0
    evidence = Counter()
    cpu = 0
    for key, v in read(mini / "metrics.json").items():
        path = mini / "states" / key
        assert reader.sha(path) == v["sha"]
        s = Mini.restore(path.read_bytes())
        guard = Guard(s)
        records = s.records()
        assert len(records) == v["n"]
        live = {s.ordinal(j) for j in range(COUNT)}
        for j, field in enumerate(s.words()):
            raw = records["raw"][:, j].tolist()
            confirmed = records["state"][:, j].tolist()
            history = deque(maxlen=4)
            old = 0
            pending = None
            for i, (x, reset) in enumerate(zip(raw, records["reset"])):
                if pending is not None:
                    pending.update(next=x, reset=bool(reset))
                    rows.append(pending)
                    pending = None
                if reset:
                    history.clear()
                    old = 0
                    first = pair = pic = None
                elif x == history[-1]:
                    if x != old:
                        old = x
                        first = i if x else None
                        pair = pic = None
                    if x:
                        pair = [i - 1, i]
                        for t in pair:
                            if t in live:
                                pic = t
                history.append(x)
                assert old == confirmed[i]
                if not (old and old != x) and i != len(raw) - 1:
                    continue
                guard.limit = i
                t = time.process_time()
                a = inspect_field(guard, field, i)
                cpu += time.process_time() - t
                assert (
                    a["source"] == key
                    and a["observation_code"] == x
                    and a["belief_code"] == old
                )
                assert a["valid_from"] == first and a["latest_pair"] == pair
                assert a["observation_image"] == (i if i in live else None)
                assert (a["belief_image"] or {}).get("ordinal") == pic
                if pic is not None:
                    assert (
                        HEADER.unpack_from(s.evidence(pic))[0]
                        == a["belief_image"]["ms"]
                        == records["ms"][pic]
                    )
                checked += 1
                if old and old != x:
                    assert a["status"] == "disputed"
                    counts = Counter(history)
                    pred = max((x, old), key=counts.__getitem__)
                    assert pred == a["forecast_code"]
                    evidence[a["trace"]] += 1
                    pending = dict(
                        key=key,
                        i=i,
                        field=field,
                        A=old,
                        B=x,
                        C=pred,
                        age=i - pair[1],
                        belief_image=pic,
                        observation_live=i in live,
                    )
            terminal += int(pending is not None)
    assert checked == len(rows) + 83 * 5
    groups = {}
    for name, data in [
        ("all", rows),
        ("same", [r for r in rows if not r["reset"]]),
        ("boundary", [r for r in rows if r["reset"]]),
    ] + [(f, [r for r in rows if r["field"] == f]) for f in s.words()]:
        if not data:
            continue
        keys = [r["key"] for r in data]
        y = {a: np.array([int(r[a] == r["next"]) for r in data]) for a in "ABC"}
        tests = {a: inference(keys, y["C"] - y[a]) for a in "AB"}
        totals = {a: int(v.sum()) for a, v in y.items()}
        groups[name] = dict(
            n=len(data),
            videos=len(set(keys)),
            totals=totals,
            neither=len(data) - totals["A"] - totals["B"],
            tests=tests,
        )
        print(name, len(data), totals, flush=True)
    passed = all(
        v["ci"][0] > 0 and v["p"] < 0.05 for v in groups["all"]["tests"].values()
    )
    write(
        root / "report.json",
        dict(
            at=reader.now(),
            complete=True,
            passed=passed,
            design=DESIGN,
            checks=checked,
            censored=terminal,
            evidence=dict(evidence),
            cpu=cpu,
            groups=groups,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
