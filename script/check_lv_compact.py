"""Independent audit of log positions, raw labels, checkpoints, and lookup overhead."""

from pathlib import Path
import sys, time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand import sources, read, write, reader, Journal, Expanded
from script_core.lv_compact import Compact, BASE, LOG, CAP, CHECK, LAST, FIRST


def check(root):
    compact, src, _ = sources(root)
    ref = read(compact / "report.json")
    run = read(root / "sealed.json")
    costs = np.zeros(3)
    n = 0
    for k, v in run["results"].items():
        f = compact / "states" / k
        assert (
            reader.sha(f) == ref["results"][k]["sha"]
            and reader.sha(root / "states" / k) == v["sha"]
        )
        cj = Compact.restore(f.read_bytes())
        ex = Expanded.restore((root / "states" / k).read_bytes())
        assert cj.log[4:] == ex.log[4:]
        old = Journal.restore((src / "states" / k).read_bytes())
        a = old.records()
        w = np.frombuffer(cj.log, dtype="<u4", count=2 * len(a), offset=BASE).reshape(
            -1, 2
        )
        assert np.array_equal(w[:, 0], a["ms"])
        assert np.array_equal(w[:, 1] >> 30, a["reset"])
        assert np.array_equal((w[:, 1] >> 20) & 1023, a["delta"])
        for j in range(5):
            assert np.array_equal((w[:, 1] >> (4 * j)) & 15, a["raw"][:, j])
        for i, p in [(0, FIRST), (len(a) - 1, LAST)] + [
            (i, CHECK + 3 * (i // 16)) for i in range(0, len(a), 16)
        ]:
            assert int.from_bytes(cj.log[p : p + 3], "little") == sum(
                16**j * int(x) for j, x in enumerate(a["state"][i])
            )
        for j, bank in enumerate([old, cj, ex]):
            start = time.process_time()
            checksum = sum(bank.at(i)[-2] for i in range(len(a)))
            costs[j] += time.process_time() - start
            assert checksum == int(a["delta"].sum())
        n += len(a)
    out = dict(
        n=n,
        us_per_independent_lookup=(costs * 1e6 / n).tolist(),
        compact=reader.sha(compact / "report.json"),
        expanded=reader.sha(root / "sealed.json"),
    )
    print(out)
    write(compact / "verified.json", out)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
