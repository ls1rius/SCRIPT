"""Collect completed, unambiguous event annotations without local 180s clipping."""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.collect_fho import NLQ, master, read, reader, write

DESIGN = "85e5b23b706cf12f2a4985da12be2238df9439a8f050e40e13369913bfe10ec5"


def collect(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    prior = ROOT / cfg["known"]
    assert reader.sha(prior) == cfg["hash"]
    historic = read(prior)["splits"]
    hashed = read(prior)["hashes"]
    for f, h in hashed.items():
        if f.startswith("fho_"):
            assert reader.sha(NLQ / f) == h
    split = {}
    eligible = defaultdict(dict)
    raw = Counter()
    for phase in ("val", "train"):
        for x in read(NLQ / ("fho_oscc-pnr_" + phase + ".json"))["clips"]:
            if not x["state_change"]:
                continue
            k = x["video_uid"]
            tag = ("known" if k in historic else "fresh") if phase == "val" else "train"
            if split.setdefault(k, tag) != tag:
                continue
            raw[tag] += 1
            eligible[k].setdefault(
                x["parent_pnr_frame"], (x["clip_pnr_frame"], x["clip_uid"])
            )
    assert raw["fresh"] == 23763
    data = {}
    reasons = Counter()
    for video in master(NLQ / "fho_main.json", eligible):
        k = video["video_uid"]
        actions = defaultdict(list)
        for clip in video["annotated_intervals"]:
            for event in clip["narrated_actions"]:
                f = event["critical_frames"]
                if f and f["pnr_frame"] in eligible[k]:
                    actions[f["pnr_frame"]].append((event, clip["clip_uid"]))
        rows = []
        for p, (local, uid) in eligible[k].items():
            if len(actions[p]) != 1:
                reasons["nonunique"] += 1
                continue
            e, ref = actions[p][0]
            f = e["critical_frames"]
            noun = {
                b["structured_noun"]
                for a in e["frames"] or []
                for b in a["boxes"]
                if b["object_type"] == "object_of_change" and b.get("structured_noun")
            }
            if not (
                e["is_valid_action"]
                and len(noun) == 1
                and e["structured_verb"]
                and e["state_transition"]
                and f.get("post_frame") is not None
                and f["post_frame"] > p
                and e["clip_critical_frames"]["pnr_frame"] == local
            ):
                reasons["missing_or_invalid"] += 1
                continue
            rows.append(
                {
                    "time": f["post_frame"],
                    "pnr": p,
                    "noun": next(iter(noun)),
                    "verb": e["structured_verb"],
                    "label": e["state_transition"].split("_-")[0],
                    "uid": uid == ref,
                }
            )
        if rows:
            assert k not in data
            data[k] = {
                "split": split[k],
                "events": sorted(rows, key=lambda a: (a["time"], a["pnr"])),
            }
    counts = {
        t: {
            "parents": sum(v["split"] == t for v in data.values()),
            "events": sum(len(v["events"]) for v in data.values() if v["split"] == t),
        }
        for t in raw
    }
    write(root / "events.json", data)
    write(
        root / "manifest.json",
        {
            "sources": hashed,
            "sha": reader.sha(root / "events.json"),
            "stats": counts,
            "excluded": reasons,
            "raw": raw,
            "parents": Counter(split.values()),
            "missing_parents": len(set(split) - set(data)),
        },
    )
    print(counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    collect(p.parse_args().out.resolve())
