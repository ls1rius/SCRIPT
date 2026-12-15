"""Read-only progress and evidence viewer. No model calls or reference labels."""
from pathlib import Path
import argparse
import json


def read(path):
    return json.loads(path.read_text())


def progress(d):
    cfg = read(d/"design.json")
    banks = read(d/"banks.json")
    stage = "writer"
    if (d/"stages.log").exists():
        stage = (d/"stages.log").read_text().splitlines()[-1]
    info = dict(stage=stage, videos=len(banks), planned_clips=cfg["clips"])
    total = scenes = invalid = fallback = sealed = sealed_clips = 0
    for key in banks:
        folder = d/key
        if (folder/"sealed.json").exists():
            mem = read(folder/"sealed.json")
            sealed += 1
            total += len(mem["clips"])
            sealed_clips += len(mem["clips"])
            scenes += len(mem["scenes"])
            invalid += sum(not c["valid"] for c in mem["clips"])
            fallback += sum(w["parsed"] is None for w in mem["windows"])
        else:
            for receipt in folder.glob("clip-*.receipt.json"):
                name = receipt.name.split(".")[0]
                total += len(read(folder/(name+".output.json"))["texts"])
    info.update(sealed_videos=sealed, completed_clips=total, sealed_scenes=scenes,
                malformed_sealed_clips=invalid, malformed_sealed_windows=fallback)
    if sealed_clips:
        info["merged_boundaries"] = sealed_clips - scenes
        info["mean_clips_per_scene"] = sealed_clips / scenes
    if (d/"prepared.json").exists():
        queries = read(d/"plan.json")
        info["different_FH"] = sum(r["F"] != r["H"] for r in queries.values())
        info["questions"] = len(queries)
    for tag, root in [("writer", d), ("reader", d/"qa")]:
        status = root/"control/queue_status.json"
        if status.exists():
            v = read(status)
            a = v.pop("admission", {})
            if a:
                v["waiting_on"] = a["watched_gpu_indices"]
                v["required_mib"] = a["minimum_free_mib"]
            info[tag] = v
    if (d/"report.json").exists():
        info["report"] = read(d/"report.json")
    return info


def case(d, uid):
    plan = read(d/"plan.json")[uid]
    key = plan["key"]
    mem = read(d/key/"sealed.json")
    baseline = Path(read(d/"design.json")["baseline"])/"7b/shards/s0"/(uid+".json")
    detail = dict(question=plan["question"], key=key, scenes=mem["scenes"],
                  boundary_calls=mem["windows"], selection=plan, clips=[], reader={})
    for i, c in enumerate(mem["clips"]):
        item = dict(clip=i, raw=c["raw"], times=c["times"], claims=c["entities"],
                    source=str(d/key/(c["call"]+".input.json")), row=c["row"])
        for a in "FH":
            item[a] = dict(rank=plan["routes"][a]["order"].index(i)+1,
                           selected=[t for t in c["times"] if t in plan[a]],
                           skipped=[t for t in c["times"] if t not in plan[a]])
        detail["clips"].append(item)
    for a in "MFH":
        src = next(b for b in "MFH" if plan[a] == plan[b])
        if src == "M":
            detail["reader"][a] = dict(source=str(baseline), output=read(baseline)["M"])
        else:
            out = d/"qa/raw"/(uid+"-"+src+".output.json")
            detail["reader"][a] = dict(source=src, output=read(out) if out.exists() else None,
                input_path=str(d/"qa/raw"/(uid+"-"+src+".input.json")))
    return detail


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--uid")
    args = ap.parse_args()
    print(json.dumps(case(args.out, args.uid) if args.uid else progress(args.out),
                     ensure_ascii=False, indent=2))
