"""Independently replay versions forward and bound joint support offline."""

from pathlib import Path
from collections import Counter, defaultdict
import sys, time, io
import numpy as np
from PIL import Image
from scipy.optimize import milp, LinearConstraint
from scipy.sparse import coo_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_mixed import read, write, reader, Mixed, Mini
from script_core.lv_transition import _trace, inventory, trace

DESIGN = "d6b3d71414032b161a99c8d8f0a94d5ae325d257ae35f892443defc64a4c4060"


def transitions(store):
    log = store.records()
    for j, field in enumerate(store.words()):
        value = 0
        sites = set()
        events = []
        for i, r in enumerate(log):
            current = int(r["state"][j])
            if value != current or r["reset"]:
                old = sites
                sites = set()
                if current and value:
                    assert not r["reset"] and old
                    events.append((field, i, old, {i - 1, i}, sites))
                value = current
            if (
                value
                and not r["reset"]
                and log[i - 1]["raw"][j] == r["raw"][j] == value
            ):
                sites.update((i - 1, i))
        yield from events


def ceiling(events, fixed):
    # One variable per optional timestamp and one per two-sided change.
    # An event can be covered only if each unsupported side receives a live image.
    stamps = sorted(
        set().union(*(s for _, _, x, y, _ in events for s in (x, y))) - fixed
    )
    if not stamps:
        return len(events), len(events)
    ix = {t: i for i, t in enumerate(stamps)}
    m = len(ix)
    rr = [0] * m
    cc = list(range(m))
    vv = [1] * m
    row = 0
    for j, (_, _, old, new, _) in enumerate(events):
        for side in (old, new):
            if fixed & side:
                continue
            row += 1
            rr.append(row)
            cc.append(m + j)
            vv.append(1)
            for t in side:
                rr.append(row)
                cc.append(ix[t])
                vv.append(-1)
    a = coo_matrix((vv, (rr, cc)), shape=(row + 1, m + len(events))).tocsc()
    out = milp(
        np.r_[np.zeros(m), -np.ones(len(events))],
        integrality=1,
        bounds=(0, 1),
        constraints=LinearConstraint(a, -np.inf, np.r_[25, np.zeros(row)]),
        options=dict(time_limit=3.0, mip_rel_gap=0.0),
    )
    chosen = {t for t in stamps if out.x[ix[t]] > 0.5}
    assert len(chosen) <= 25
    live = fixed | chosen
    achieved = sum(bool(x & live and y & live) for _, _, x, y, _ in events)
    assert abs(achieved + out.fun) < 1e-5
    return achieved, int(np.floor(-out.mip_dual_bound + 1e-5))


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    mix, mini = [ROOT / spec[a] for a in ("mixed", "mini")]
    assert reader.sha(mix / "sealed.json") == spec["seal"]
    assert reader.sha(mix / "metrics.json") == read(mix / "sealed.json")["sha"]
    assert reader.sha(mini / "metrics.json") == spec["mini_sha"]
    prior = read(mini / "metrics.json")
    videos = {}
    total = Counter()
    fields = defaultdict(Counter)
    rows = []
    for k, r in read(mix / "metrics.json").items():
        p, q = [d / "states" / k for d in (mix, mini)]
        assert reader.sha(p) == r["sha"] and reader.sha(q) == prior[k]["sha"]
        a, b = Mixed.restore(p.read_bytes()), Mini.restore(q.read_bytes())
        assert a.log[4:] == b.log[4:]
        events = list(transitions(a))
        c = Counter(events=len(events), distinct=len({e[1] for e in events}))
        low, high = ceiling(events, set(inventory(a, True)))
        c.update(bound=high, feasible=low)
        for arm, store in [("U", a), ("A", a), ("D", b)]:
            live = inventory(store, arm == "U")
            mask = set(live)
            for field, i, old, new, allnew in events:
                assert new <= allnew
                t = _trace(store, field, i, live)
                late = _trace(store, field, i, live, True)
                assert (
                    t["source"] == k
                    and t["cause"] == "replacement"
                    and t["old"] == late["old"]
                )
                stamps = []
                for side, options in (
                    (t["old"], old),
                    (t["new"], new),
                    (late["new"], allnew),
                ):
                    s = side["image"]
                    v = max(options & mask, default=None)
                    assert v == (s["ordinal"] if s else None)
                    stamps.append(v)
                x, y, z = stamps
                if x is not None and y is not None:
                    actual = trace(store, field, i, full_only=arm == "U", images=True)
                    assert x < y
                    for side in ("old", "new"):
                        packet = actual[side]["image"]
                        with Image.open(io.BytesIO(packet["jpeg"])) as im:
                            im.load()
                            assert im.size == (
                                (336, 196)
                                if packet["quality"] == "large"
                                else (144, 84)
                            )
                stats = {
                    arm + "_" + name: int(v)
                    for name, v in [
                        ("old", x != None),
                        ("new", y != None),
                        ("both", x != None and y != None),
                        ("neither", x == None and y == None),
                        ("late", x != None and z != None),
                    ]
                }
                c.update(stats)
                fields[field].update(stats)
                if arm == "U":
                    fields[field]["events"] += 1
                rows.append(
                    dict(key=k, field=field, i=i, arm=arm, old=x, new=y, later=z)
                )
        assert c["U_both"] <= c["A_both"] <= high
        videos[k] = dict(c)
        total.update(c)
        write(root / "progress.json", dict(done=len(videos), at=reader.now()))
    assert total["events"] == 6866 and len(videos) == 83
    print(total, fields)
    write(
        root / "report.json",
        dict(
            design=DESIGN,
            totals=dict(total),
            fields=dict(fields),
            videos=videos,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
