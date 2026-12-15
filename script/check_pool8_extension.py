"""Cross-check both complete expanded streaming shards without reading QA labels."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_pool8_extension import LIMIT, read, reader, write
from script_core.delay_protocol import profile


def combine(study):
    spec = profile(study, "capture")
    rows = read(study / "captures.json")
    expected = {r["key"]: r for r in rows}
    assert len(expected) == len(rows) == spec.videos
    cases = {}
    uids = set()
    for shard, _ in spec.chunks:
        out = study / ("gpu-" + shard)
        reader.clean.verify(out)
        assert reader.sha(out / "design.json") == spec.capture
        assert read(out / "control/queue_status.json")["state"] == "complete"
        report = read(out / "report.json")
        assert report["complete"]
        p = read(out / "protocol.json")
        src = Path(p["source"])
        reader.clean.verify(src)
        assert p["captures"] == read(study / (shard + ".captures.json"))
        sample = read(out / "cases.json")
        assert set(sample) == {r["key"] for r in rows if r["batch"] == shard}
        for k, q in sample.items():
            rec = expected[k]
            assert k not in cases
            assert reader.sha(study / (k + ".tape")) == rec["sha"]
            prev = read(src / "shards/s0" / (k + ".json"))
            assert q["times"] == prev["choices"]["i4"] and q["uids"] == prev["uids"]
            assert set(q["uids"]).isdisjoint(uids)
            uids.update(q["uids"])
            data = read(out / "shards/s0" / (k + ".json"))
            n = rec["n"]
            case = {
                "n": n,
                "admitted": rec["accepted"],
                "questions": len(q["uids"]),
                "same": data["frequent"]["digest"] == data["once"]["digest"],
            }
            for policy, queries in [
                ("frequent", len({192, *range(300, n, 300), n})),
                ("once", 1),
            ]:
                v = dict(data[policy])
                assert (
                    v["queries"] == queries
                    and v["peak"] <= LIMIT
                    and v["inputs"] % 4 == 0
                )
                assert v["read"] % 4 == 0 and v["read"] <= 4 * queries
                assert v["inputs"] + v["lost"] >= rec["accepted"]
                lists = v.pop("selected")
                assert v["changes"] == sum(
                    x != y for x, y in zip(lists, q["times"], strict=True)
                )
                case[policy] = v
            cases[k] = case
    assert len(uids) == spec.questions and len(cases) == spec.videos
    result = {
        "at": reader.now(),
        "complete": True,
        "videos": len(cases),
        "questions": len(uids),
        "arrivals": sum(v["n"] for v in cases.values()),
        "admitted": sum(v["admitted"] for v in cases.values()),
        "state_differences": sum(not v["same"] for v in cases.values()),
    }
    assert result["arrivals"] == spec.arrivals
    for policy in ("frequent", "once"):
        group = [v[policy] for v in cases.values()]
        result[policy] = {
            k: sum(v[k] for v in group)
            for k in (
                "lost",
                "pressure",
                "queries",
                "inputs",
                "read",
                "jpeg_changes",
                "changes",
            )
        }
        result[policy]["peak"] = max(v["peak"] for v in group)
    result["exact"] = result["state_differences"] == 0 and all(
        result[a]["changes"] == result[a]["jpeg_changes"] == 0
        for a in ("frequent", "once")
    )
    write(study / "summary.json", dict(result, cases=cases))
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--study", type=Path, required=True)
    combine(p.parse_args().study.resolve())
