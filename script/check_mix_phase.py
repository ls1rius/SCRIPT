"""Independent check of swaps against protected score ranks and annotated seconds."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_recent_answers import score_index
from script.check_recent_replica import exact
from script.read_jitter import read, write
from script.run_prefix_delay import inputs


def audit(root):
    parent = ROOT / read(root / "design.json")["source"]
    older = score_index(parent)
    latest = score_index(root)
    data = read(root / "report.json")
    report = {r["uid"]: r for r in data["rows"]}
    labels = {}
    net = Counter()
    pairs = Counter()
    for d in read(parent / "design.json")["sources"]:
        for gpu in sorted((ROOT / d).glob("**/gpu-32")):
            src = Path(read(gpu / "protocol.json")["src"])
            if src not in labels:
                cfg = read(src / "protocol.json")
                labels[src] = inputs(Path(cfg["base"]), Path(cfg["source"]))[1]
            for k in read(gpu / "cases.json"):
                rec = read(gpu / "shards/s0" / f"{k}.json")
                for u, row in rec["rows"].items():
                    g = labels[src][u]
                    end = g["bounds"][1]
                    assert g["video"] == k and older[u][:2] == latest[u][:2]
                    y = "ABCD".index(g["answer"])
                    for p, lag in [("E30", 30), ("L600", 600)]:
                        base = older[u][2][p]
                        z = row[p]
                        assert z["n"] == end + lag
                        top = set(np.argsort(-np.array(z["scores"]), kind="stable")[:8])
                        value = {}
                        for a, j in [("first", 161), ("second", 165)]:
                            tag = p + "_" + a
                            pos = int(end + lag + j - 192)
                            seq = [int(x) for x in base["times"]]
                            active = (
                                not top.intersection({j, j + 1})
                                and pos in seq
                                and pos + 1 not in seq
                            )
                            assert active == (tag in latest[u][2])
                            changed = latest[u][2].get(tag, base)
                            if active:
                                seq[seq.index(pos)] += 1
                                pairs[tag] += 1
                            assert seq == [int(t) for t in changed["times"]]
                            value[a] = int(np.argmax(changed["raw"]) == y)
                            assert report[u]["ok"][tag] == value[a]
                        if p == "E30":
                            net[k] += value["second"] - value["first"]
    t = data["phases"]["E30"]["difference"]["ok"]
    assert (
        len(net) == 39
        and sum(pairs.values()) == 965
        and sum(net.values()) == t["net"]
        and exact(list(net.values())) == t["video_sign_flip_p"]
    )
    result = {
        "complete": True,
        "calls": pairs,
        "net": sum(net.values()),
        "p": exact(list(net.values())),
    }
    write(root / "checked.json", result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    audit(p.parse_args().out.resolve())
