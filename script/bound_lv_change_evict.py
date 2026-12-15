"""Offline integer ceilings over exactly the pairs that the online writer emitted."""

import sys
from pathlib import Path
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_change_evict import (
    inputs,
    reader,
    read,
    write,
    transitions,
    Anchor,
    FULL,
    PAIRS,
)


def solve(events, fixed, protect):
    pairs = {}
    for _, i, x, _, _ in events:
        pairs.setdefault(i, {max(x), i})
    ids = sorted(pairs)
    m = len(ids)
    n = m + len(events)
    if not m:
        return dict(covered=0, bound=0, chosen=[])
    left = np.zeros(n)
    left[max(0, m - protect) : m] = 1
    row = [0] * m
    col = list(range(m))
    data = [1] * m
    k = 0
    for j, (_, i, x, y, _) in enumerate(events):
        for evidence in (x, y):
            if fixed & evidence:
                continue
            k += 1
            row.append(k)
            col.append(m + j)
            data.append(1)
            for h, t in enumerate(ids):
                if pairs[t] & evidence:
                    row.append(k)
                    col.append(h)
                    data.append(-1)
    matrix = coo_matrix((data, (row, col)), shape=(1 + k, n)).tocsc()
    capacity = min(m, PAIRS)
    result = milp(
        np.r_[np.zeros(m), -np.ones(n - m)],
        integrality=1,
        bounds=Bounds(left, np.ones(n)),
        constraints=LinearConstraint(
            matrix, np.r_[capacity, np.full(k, -np.inf)], np.r_[capacity, np.zeros(k)]
        ),
        options=dict(time_limit=8.0, mip_rel_gap=0.0),
    )
    assert result.x is not None
    picked = [i for j, i in enumerate(ids) if result.x[j] > 0.5]
    assert len(picked) == capacity and (
        not protect or set(ids[-protect:]) <= set(picked)
    )
    live = fixed.union(*(pairs[t] for t in picked))
    value = sum(bool(x & live and y & live) for _, _, x, y, _ in events)
    assert abs(value + result.fun) < 1e-5
    return dict(
        covered=value, bound=int(np.floor(-result.mip_dual_bound + 1e-5)), chosen=picked
    )


def run(root):
    inputs(root)
    cp = ROOT / read(root / "design.json")["source"]
    rows = {}
    for k, v in read(cp / "metrics.json").items():
        p = cp / "states" / (k + "_H")
        assert reader.sha(p) == v["sha"]["H"]
        obj = Anchor.restore(p.read_bytes())
        events = list(transitions(obj))
        fixed = {obj.ordinal(i) for i in range(FULL)}
        rows[k] = {
            str(protect): solve(events, fixed, protect) for protect in (0, 5, 10)
        }
    totals = {
        p: {x: sum(row[p][x] for row in rows.values()) for x in ("covered", "bound")}
        for p in ("0", "5", "10")
    }
    assert totals["10"]["covered"] == 862 and totals["10"]["bound"] == 862
    print(totals)
    write(
        root / "bound.json",
        dict(design=reader.sha(root / "design.json"), totals=totals, rows=rows),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
