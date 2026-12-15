"""At the last queryable instant of each confirmed version compare newest vs any support."""

from pathlib import Path
from collections import Counter
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_journal import paths, read, write, reader, Journal
from script_core.lv_version_links import resolve


def evaluate(root, k):
    path = root / "states" / k
    assert reader.sha(path) == read(root / "verified" / (k + ".json"))["sha"]
    state = Journal.restore(path.read_bytes())
    data = state.records()
    live = set(x[0] for x, _ in state.images.read(state.images.data))
    c = Counter()
    for j, name in enumerate(state.words()):
        v = data["state"][:, j]
        raw = data["raw"][:, j]
        changes = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
        ends = np.r_[changes[1:], len(v)]
        for a, b in zip(changes, ends):
            if not v[a]:
                continue
            c["versions"] += 1
            matches = [i for i in range(a, b) if raw[i - 1] == raw[i] == v[a]]
            assert matches and matches[0] == a
            possible = {t for i in matches for t in (i - 1, i)}
            saved = possible & live
            recent = bool({matches[-1] - 1, matches[-1]} & live)
            c["recent"] += recent
            c["any"] += bool(saved)
            c["rescued"] += bool(saved) and not recent
            if (saved and not recent) or c["versions"] % 31 == 1:
                info = resolve(state, name, int(b - 1))
                assert info["valid_from"] == a and info["invalidated_at"] == (
                    b if b < len(v) else None
                )
                hit = info["image"]
                assert (hit and hit["ordinal"]) == max(saved, default=None)
                if hit:
                    assert state.evidence(hit["ordinal"]) is not None
                    assert hit["support_pair"][1] in matches
                c["direct_checks"] += 1
    return c


def run(root, partial):
    paths(root)
    keys = sorted(p.stem for p in (root / "verified").glob("*.json"))
    assert len(keys) == 83 or partial
    total = Counter()
    per = {}
    for k in keys:
        per[k] = dict(evaluate(root, k))
        total.update(per[k])
    data = dict(at=reader.now(), n=len(keys), totals=dict(total), videos=per)
    print(len(keys), total)
    if not partial:
        ref = read(root / "state_audit.json")["totals"]
        assert (
            total["versions"] == ref["versions"]
            and total["any"] == ref["versions_linked"]
        )
    write(root / ("links_partial.json" if partial else "links.json"), data)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2:] == ["partial"])
