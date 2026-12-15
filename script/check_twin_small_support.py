"""How many maximal same-label runs lose all direct image support after compression?"""

from pathlib import Path
import sys
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_small import Small, read, write, reader, sources
from script_core.twin_edge import Edge
from script_core.twin_phase import Phase


def run(root):
    edge, _ = sources(root)
    phase = ROOT / read(root / "design.json")["source"]
    report = read(root / "report.json")
    records = read(root / "records.json")
    prior = read(edge / "records.json")
    second = read(phase / "records.json")
    stats = {}
    for a, rec in report["summary"].items():
        counts = Counter()
        for k, v in records.items():
            f = root / "states" / f"{k}_{a}.bin"
            assert reader.sha(f) == v["arms"][a]["sha"]
            obj = Small.restore(f.read_bytes())
            if a in ("P", "D"):
                path = edge / "states" / f"{k}_{a}.bin"
                assert reader.sha(path) == prior[k]["arms"][a]["sha"]
                old = Edge.restore(path.read_bytes())
            else:
                offset = int(a == "odd")
                path = phase / "states" / f"{k}_{offset}P.bin"
                assert reader.sha(path) == second[k]["phases"][offset]["sha"]["P"]
                old = Phase.restore(path.read_bytes())
            large = old.read()
            small = obj.read()
            assert small == sorted(sorted(large, key=lambda x: (-x[0][2], x[0][3]))[:2])
            for name, items in [("two", small), ("eight", large)]:
                versions = {obj.version(m[0])["start"] for m, _ in items}
                counts[name] += len(versions)
                counts[name + "_last"] += int(obj.version()["start"] in versions)
        assert counts["two"] == rec["supported"]
        stats[a] = dict(counts)
        print(a, counts)
    write(root / "support.json", dict(exploratory=True, stats=stats))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
