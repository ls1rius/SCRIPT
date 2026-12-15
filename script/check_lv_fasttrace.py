"""Audit all disputed fields by a separate forward scan and next-event table."""

from pathlib import Path
import sys, time
from collections import Counter, defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand import reader, read, write, Journal
from script_core.lv_fasttrace import Trace
from script_core.online_retention import spread


class Guard(Trace):
    __slots__ = ("limit",)

    def at(self, i):
        assert i <= self.limit
        return super().at(i)


def run(root):
    assert (
        reader.sha(root / "design.json")
        == "276b4963c77eeeebaad1d2b0904f177b8b342575c33b495f11119d61ec29a492"
    )
    cfg = read(root / "design.json")
    assert reader.sha(ROOT / "script_core/lv_fastlookup.py") == cfg["fast"]
    src = ROOT / cfg["source"]
    assert reader.sha(src / "sealed.json") == cfg["sha"]
    journal = (
        ROOT
        / read(ROOT / read(src / "design.json")["source"] / "design.json")["source"]
    )
    totals = defaultdict(Counter)
    nqueries = 0
    cpu = 0.0
    rows = []
    for k, v in read(src / "sealed.json")["results"].items():
        path = src / "states" / k
        assert reader.sha(path) == v["sha"]
        obj = Guard.restore(path.read_bytes())
        ref = journal / "states" / k
        assert reader.sha(ref) == read(journal / "verified" / (k + ".json"))["sha"]
        records = Journal.restore(ref.read_bytes()).records()
        masks = {c: set(spread(len(records), c)) for c in (152, 169)}
        assert masks[169] == {obj.images.ordinal(j) for j in range(169)}
        observations = defaultdict(list)
        reset = records["reset"].tolist()
        for j, field in enumerate(obj.words()):
            state = records["state"][:, j].tolist()
            raw = records["raw"][:, j].tolist()
            ends = [None] * len(state)
            for i in reversed(range(len(state) - 1)):
                ends[i] = (
                    i + 1 if reset[i + 1] or state[i] != state[i + 1] else ends[i + 1]
                )
            for i, b in enumerate(state):
                if reset[i] or i == 0 or state[i - 1] != b:
                    start = i if b else None
                    pair = None
                    pic = {c: None for c in masks}
                    sites = set()
                if reset[i] or i == 0:
                    recent = []
                recent = (recent + [raw[i]])[-4:]
                if b and not reset[i] and raw[i - 1] == raw[i] == b:
                    pair = [i - 1, i]
                    for t in pair:
                        sites.add(t)
                        for c, m in masks.items():
                            if t in m:
                                pic[c] = dict(
                                    ordinal=t, ms=int(records[t]["ms"]), pair=pair
                                )
                dispute = b and b != raw[i]
                if not dispute and i != len(state) - 1:
                    continue
                end = ends[i] if b else None
                cause = (
                    "open"
                    if end is None
                    else (
                        "reset"
                        if reset[end]
                        else "replacement" if state[end] else "withdrawn"
                    )
                )
                invalid = (
                    None
                    if end is None
                    else dict(ordinal=end, ms=int(records[end]["ms"]), cause=cause)
                )
                forecast = (
                    b if dispute and recent.count(b) > recent.count(raw[i]) else raw[i]
                )
                observations[i].append(
                    (field, raw[i], b, start, pair, pic[169], invalid, forecast)
                )
                if not dispute:
                    continue
                info = dict(key=k, i=i, field=field, cause=cause)
                for c, m in masks.items():
                    seen = i in m
                    supported = pic[c] is not None
                    # Under a circular shift, map i to each available slot once.
                    feasible = any(
                        (s - i + t) % len(state) in m for s in m for t in sites
                    )
                    counts = dict(
                        n=1,
                        observation=int(seen),
                        support=int(supported),
                        both=int(seen and supported),
                        possible=int(feasible),
                    )
                    for group in ("all", cause):
                        totals[str(c) + "_" + group].update(counts)
                    info[str(c)] = counts
                rows.append(info)
        for i, checks in observations.items():
            obj.limit = i
            start = time.process_time()
            x = obj.query(i)
            cpu += time.process_time() - start
            nqueries += 1
            obj.limit = len(records) - 1
            y = obj.query(i, retrospective=True)
            assert (
                x["source"] == k
                and x["ordinal"] == i
                and x["ms"] == int(records[i]["ms"])
            )
            assert x["observation_image"] == (i if i in masks[169] else None)
            for field, a, b, first, pair, pic, invalid, forecast in checks:
                f = x["fields"][field]
                assert "invalidated" not in f and y["fields"][field] == dict(
                    f, invalidated=invalid
                )
                assert (
                    f["observation_code"],
                    f["belief_code"],
                    f["valid_from"],
                    f["latest_pair"],
                    f["belief_image"],
                    f["forecast_code"],
                ) == (a, b, first, pair, pic, forecast)
                if pic:
                    assert obj.evidence(pic["ordinal"]) is not None
    assert len(rows) == 35639
    print(nqueries, cpu, dict(totals))
    write(
        root / "report.json", dict(queries=nqueries, cpu=cpu, totals=totals, rows=rows)
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
