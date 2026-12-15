"""Account separately for sampling, admission, eviction and readout misses."""

import sys
from pathlib import Path
from collections import Counter
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script_core.live_index import tape
from script_core.sealed_index import HEADER
from script_core.stream_merge import admit


def read(p):
    return json.loads(p.read_text())


def audit(root):
    d = root / "gpu"
    banks = read(root / "routes.json")
    records = read(root / "stream_hashes.json")
    assert len(banks) == 83 and banks.keys() == records.keys()
    rows = read(root / "report.json")["rows"]
    annotations = read(
        ROOT / "workdirs/online-cell-capacity-20261213-r1/locations.json"
    )
    spans = {r["uid"]: r["interval"] for r in annotations["rows"]}
    counts = {
        part: {a: Counter() for a in ("archive", "E", "T")}
        for part in ("all", "short", "long")
    }
    all_n = total = 0
    for k, b in banks.items():
        for name in "ET":
            p = root / "banks" / (k + "." + name)
            assert (
                records[k][name]
                == b[name]["sha"]
                == hashlib.sha256(p.read_bytes()).hexdigest()
            )
        with (d / "tapes" / k).open("rb") as stream:
            times = np.array([HEADER.unpack_from(p)[0] for p in tape(stream)]) / 1000
        candidate = times[[admit(i) for i in range(len(times))]]
        all_n += len(times)
        total += len(candidate)
        for r in rows:
            if r["key"] != k:
                continue
            lo, hi = spans[r["uid"]]
            sampled = bool(np.any((times >= lo) & (times < hi)))
            entered = bool(np.any((candidate >= lo) & (candidate < hi)))
            for a in counts["all"]:
                flags = [sampled, entered, bool(r[a]["192"]), bool(r[a]["16"])]
                assert flags == sorted(flags, reverse=True)
                loss = ["unsampled", "not_admitted", "evicted", "not_read", "hit"][
                    sum(flags)
                ]
                for part in ("all", "short" if hi - lo <= 10 else "long"):
                    counts[part][a][loss] += 1
    assert all_n == 340416 and total == 63242
    report = dict(matched_states=166, arrivals=all_n, admitted=total, counts=counts)
    (root / "audit.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
