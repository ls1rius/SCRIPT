"""Read-only consistency checks for the linked LVBench memory experiments."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_key_factor import audit as factor_audit
from script.audit_pack6_costs import run
from script.audit_pooled_space import audit as space_audit
from script.read_key_factor import summarize
from script.run_online_pilot import read, reader
from script_core.equal_bytes import LIMIT


def summary(w):
    def case(name):
        return w / f"online-{name}-20261213-r1"

    records = {}
    for name in (
        "key8",
        "key8-latency",
        "route8",
        "pack6",
        "pack6-history",
        "pack6-shift",
        "pack6-cycle",
        "pack6-once",
        "key-factor",
        "pool8",
    ):
        root = case(name)
        for worker in [root / "gpu", *sorted(root.glob("part-*"))]:
            reader.clean.verify(worker)
            assert reader.sha(worker / "design.json") == reader.sha(
                root / "design.json"
            )
            assert read(worker / "control/queue_status.json")["state"] == "complete"
            progress = read(worker / "shards/s0/progress.json")
            assert progress["completed"] == progress["planned"]
        result = read(root / "gpu/report.json")
        assert result["complete"]
        records[name] = result
    assert run(
        case("key-schedule") / "costs.json",
        case("key8") / "gpu",
        case("pack6-history") / "gpu",
    ) == read(case("pack6-cycle") / "costs.json")
    keyed = read(case("key8") / "report.json")
    packed = read(case("pack6-shift") / "report.json")
    route = read(case("pack6-shift") / "route.json")
    assert keyed["complete"] and packed["complete"]
    assert (
        route["all"]["correct"]["route_key8"]
        == records["route8"]["all"]["correct"]["route8"]
    )
    assert route["all"]["correct"]["A"] == packed["correct"]["A"]
    assert records["pack6-shift"]["exact"] and not records["pack6-shift"]["tapes"]
    old = {r["uid"]: r for r in keyed["rows"]}
    assert len(old) == len(packed["rows"]) == 1274
    for row in packed["rows"]:
        r = old[row["uid"]]
        assert row["key"] == r["key"] and all(
            row["pred"][k] == v for k, v in r["pred"].items()
        )
    print("QA", packed["correct"], route["all"]["correct"])
    new = case("key-factor")
    assert records["key-factor"]["exact"]
    fact = read(new / "report.json")
    assert fact["complete"] and fact["effects_pp"] == summarize(fact["rows"])
    assert (
        fact["correct"]["m4"] == packed["correct"]["A"]
        and fact["correct"]["i1"] == keyed["metrics"]["key8"]["correct"]
    )
    checks = factor_audit(new, case("route8") / "gpu")
    stored = read(new / "audit.json")
    assert all(checks[f] == stored[f] for f in ("spans", "rules", "routed"))
    print("factor", fact["correct"], checks["routed"]["all"]["correct"])
    space = space_audit(case("key8") / "gpu")
    assert space["rows"] == read(case("pool8") / "space.json")["rows"]
    for k, r in records["pool8"]["cases"].items():
        assert r["canonical_vs_tape"] == 0
        for name in ("pool8", "mix6", "key8"):
            assert all(r[name]["match"]) and r[name]["peak"] <= 2**20
            if name != "pool8":
                assert r[name]["previous_differences"] == 0
        print(k, r["pool8"]["pressure"], r["pool8"]["peak"])
    for name in ("pool8", "mix6", "key8"):
        print(
            name,
            [
                round(
                    sum(
                        np.mean(r[name][f]) for r in records["pool8"]["cases"].values()
                    ),
                    4,
                )
                for f in ("update_s", "read_s", "total_s")
            ],
        )
    for exp in ("pack6-cycle", "pack6-once"):
        cases = records[exp]["cases"]
        assert set(cases) == set(records["key8"]["checks"]) and len(cases) == 2
        for k, rec in cases.items():
            assert rec["canonical_vs_tape"] == 0
            for arm in ("scan", "key8", "mix6"):
                v = rec[arm]
                assert v["peak"] <= LIMIT and v["match"] == [True] * 3
                if exp == "pack6-once":
                    assert v["same_cache"] and v["same_last"]
                else:
                    assert (
                        v["encodes"]
                        == {
                            "scan": 4800,
                            "key8": records["key8"]["checks"][k]["admissions"],
                            "mix6": 908,
                        }[arm]
                    )
                np.testing.assert_allclose(
                    v["total_s"], np.add(v["update_s"], v["read_s"]), rtol=0, atol=1e-9
                )
        for arm in ("scan", "key8", "mix6"):
            v = [
                sum(np.mean(case[arm][f]) for case in cases.values())
                for f in ("update_s", "read_s", "total_s")
            ]
            print(exp, arm, np.round(v, 4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workdirs", type=Path, default=ROOT / "workdirs")
    summary(p.parse_args().workdirs.resolve())
