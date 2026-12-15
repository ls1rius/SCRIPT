"""Join complete positive Ego4D OSCC intervals with local media and master events."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_nlq_overlap import DATA, NLQ, read, reader, write


def master(path, allowed):
    with path.open("rb") as f:
        # Parse one video at a time, preserving the original nested annotations.
        start = False
        for line in f:
            if line == b'  "videos": [\n':
                start = True
                break
        assert start
        buf = []
        for line in f:
            if line.startswith(b"  ]"):
                assert not buf
                return
            buf.append(line)
            if line.rstrip() in (b"    },", b"    }"):
                if any(
                    line.startswith(b'      "video_uid":')
                    and line.split(b'"')[3].decode() in allowed
                    for line in buf
                ):
                    yield json.loads(b"".join(buf).rstrip().rstrip(b","))
                buf = []
    raise ValueError("unterminated videos")


def collect(out):
    paths = [
        DATA / "uid_to_ego4d.json",
        NLQ / "fho_main.json",
        *[NLQ / f"fho_oscc-pnr_{s}.json" for s in ("train", "val")],
    ]
    hashes = {p.name: reader.sha(p) for p in paths}
    idx = defaultdict(list)
    for u, x in read(paths[0]).items():
        if (DATA / "videos" / (u + ".mp4")).is_file():
            idx[x["video_uid"]].append((x["starting_sec"], x["ending_sec"], u))
    bykey = defaultdict(list)
    videos = {}
    overlap = set()
    for part in ("val", "train"):
        clips = read(NLQ / f"fho_oscc-pnr_{part}.json")["clips"]
        for r in clips:
            if not r["state_change"]:
                continue
            v = r["video_uid"]
            candidates = sorted(
                (a, b, u)
                for a, b, u in idx.get(v, [])
                if a <= r["parent_start_sec"] < r["parent_end_sec"] <= b
            )
            if not candidates:
                continue
            a, b, u = candidates[0]
            assert b - a == 180
            if videos.setdefault(v, part) != part:
                overlap.add(v)
                continue
            assert (
                abs(
                    (r["parent_end_frame"] - r["parent_start_frame"])
                    - 30 * (r["parent_end_sec"] - r["parent_start_sec"])
                )
                < 0.01
            )
            bykey[v, r["parent_pnr_frame"]].append(
                {
                    "clip": u,
                    "start": a,
                    "id": r["unique_id"],
                    "uid": r["clip_uid"],
                    "clip_pnr": r["clip_pnr_frame"],
                    "start_frame": r["parent_start_frame"],
                    "time": r["parent_start_sec"]
                    + (r["parent_pnr_frame"] - r["parent_start_frame"]) / 30,
                    "aliases": len(candidates),
                }
            )
    print("sources", Counter(videos.values()), "pnrs", len(bykey), flush=True)
    write(
        out / "input.json",
        {
            "hashes": hashes,
            "excluded_train_sources": sorted(overlap),
            "splits": videos,
            "rows": [
                {"video": v, "pnr": p, "matches": rows}
                for (v, p), rows in sorted(bykey.items())
            ],
        },
    )
    actual = defaultdict(list)
    seen = set()
    for video in master(paths[1], videos):
        v = video["video_uid"]
        assert v not in seen
        seen.add(v)
        for clip in video["annotated_intervals"]:
            for a in clip["narrated_actions"]:
                z = a["critical_frames"]
                if not z or (v, z["pnr_frame"]) not in bykey:
                    continue
                nouns = sorted(
                    {
                        b["structured_noun"]
                        for f in a["frames"] or []
                        for b in f["boxes"]
                        if b["object_type"] == "object_of_change"
                        and b.get("structured_noun")
                    }
                )
                actual[v, z["pnr_frame"]].append(
                    {
                        "uid": clip["clip_uid"],
                        "event": a["uid"],
                        "start_frame": a["start_frame"],
                        "valid": a["is_valid_action"],
                        "frames": z,
                        "clip_pnr": a["clip_critical_frames"]["pnr_frame"],
                        "verb": a["structured_verb"],
                        "category": a["state_transition"],
                        "nouns": nouns,
                    }
                )
    print(
        "sources",
        len(seen),
        "missing",
        len(set(videos) - seen),
        "master",
        len(actual),
        Counter(len(z) for z in actual.values()),
        flush=True,
    )
    write(
        out / "master.json",
        [{"video": v, "pnr": p, "actions": a} for (v, p), a in sorted(actual.items())],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    collect(p.parse_args().out.resolve())
