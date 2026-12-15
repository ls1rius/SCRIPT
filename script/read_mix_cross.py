"""Video-exclusive fits for a fixed-delay replication of the mixed reader."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_age_route import records, train
from script.read_mixed import (
    HEADER,
    RecentKey8,
    mixed,
    prepare_parts,
    probability,
    read,
    reader,
    write,
)
from script.run_prefix_delay import inputs

DESIGN = "4bce4758e79e3d06410583e866fda7c8a347dbef86bc431b3f6836212cc02104"


def folds(data):
    models = {}
    for key in sorted({x[0] for x in data}):
        subset = [x for x in data if x[0] != key]
        model, others, train_uids = train(subset)
        assert key not in others and len(others) == 38
        assert not train_uids.intersection(u for k, u, _, _ in data if k == key)
        models[key] = {
            "params": model,
            "train_keys": sorted(others),
            "samples": len(subset),
        }
    return models


def construct(root):
    assert reader.sha(root / "design.json") == DESIGN
    plan = read(root / "design.json")
    originals = [ROOT / s for s in plan["sources"]]
    reference = ROOT / plan["mixed_parent"]
    assert read(reference / "checked.json")["complete"]
    for f in ("script_core/mixed_read.py", "script_core/age_route.py"):
        assert reader.sha(ROOT / f) == reader.sha(reference / "part-0/runtime" / f)
    data = [(k, u, p, s) for base in originals for k, u, p, s, _ in records(base)]
    assert len(data) == 714 and len({u for _, u, _, _ in data}) == 275
    assert train(data)[0] == read(ROOT / plan["age_parent"] / "model.json")
    models = folds(data)
    assert len(models) == 39
    assert not set(models).intersection(
        r["key"] for r in read(reference / "report.json")["rows"]
    )
    tasks, imgs, details, labels, old = {}, {}, {}, {}, {}
    sources = set()
    scoremap = {(u, p): s for _, u, p, s in data}
    for srcid, base in enumerate(originals):
        paths = {}
        for gpu in base.glob("**/gpu-32"):
            cfg = read(Path(read(gpu / "protocol.json")["src"]) / "protocol.json")
            src = Path(cfg["source"])
            sources.add(src)
            if srcid == 0:
                labels.update(inputs(Path(cfg["base"]), src)[1])
            for k in read(gpu / "cases.json"):
                paths[k] = gpu / "shards/s0"
        if srcid:
            for r in read(base / "report.json")["rows"]:
                labels[r["uid"]] = {"video": r["key"], "answer": r["answer"]}
        for part in sorted(base.glob("part-*")):
            reader.clean.verify(part)
            assert read(part / "control/queue_status.json")["state"] == "complete"
            for k, qs in read(part / "cases.json").items():
                folder = paths[k]
                rec = read(folder / (k + ".json"))
                for u, q in qs.items():
                    assert u not in old and labels[u]["video"] == k
                    old[u] = read(part / "shards/s0" / f"{u}.json")
                    arms = {}
                    details[u] = {}
                    for p, v in rec["rows"][u].items():
                        n = v["n"]
                        s = scoremap.pop((u, p))
                        assert (
                            s == v["scores"]
                            and v["times"] == old[u][p + "_W32"]["times"]
                        )
                        path = folder / k / f"{n}.bin"
                        assert reader.sha(path) == rec["hashes"][path.name]
                        bank = RecentKey8.restore(path.read_bytes(), 32)
                        times = [
                            HEADER.unpack_from(x)[0] / 1000
                            for x in bank.entries.values()
                        ]
                        seq = mixed(times, s)
                        arms[p] = seq
                        prob = probability(s, models[k]["params"])
                        details[u][p] = {
                            "key": k,
                            "source": srcid,
                            "prob": prob,
                            "switch": prob >= 0.5,
                            "overlap": len(set(v["times"]) & set(seq)),
                        }
                        for t in seq:
                            x = bank.entries[int(t)]
                            stamp, size = HEADER.unpack_from(x)
                            rgb = x[8 : 8 + size]
                            assert (
                                stamp == round(t * 1000)
                                and imgs.setdefault(k, {}).setdefault(
                                    f"{stamp}.jpg", rgb
                                )
                                == rgb
                            )
                    tasks.setdefault(k, {})[u] = {
                        "prompt": q["prompt"],
                        "selections": arms,
                    }
    assert not scoremap and len(sources) == 1
    buckets = [[] for _ in range(3)]

    def weight(k):
        return sum(len(v["selections"]) for v in tasks[k].values())

    for k in sorted(tasks, key=lambda x: (-weight(x), x)):
        min(buckets, key=lambda keys: sum(weight(j) for j in keys)).append(k)
    return buckets, tasks, imgs, details, sources.pop(), models, labels, old


def prepare(root):
    buckets, tasks, imgs, details, src, models, _, _ = construct(root)
    write(root / "models.json", models)
    prepare_parts(root, buckets, tasks, imgs, details, src, DESIGN)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    prepare(p.parse_args().out.resolve())
