"""Estimate the maximum paired gain possible from changing only retrieved frames."""
import argparse
import json
from pathlib import Path
from hashlib import sha256


def read(path):
    return json.loads(path.read_bytes())


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"changed input {path}")
    return json.loads(data)


def audit(memory, routes):
    clips = memory['clips']
    spans = [s['span'] for s in memory['scenes']]
    if (any(lo >= hi for lo, hi in spans) or
            [i for lo, hi in spans for i in range(lo, hi)] != list(range(len(clips)))):
        raise ValueError("invalid scene partition")
    owner = {t: i for i, c in enumerate(clips) for t in c['times']}
    if len(owner) != sum(len(c['times']) for c in clips):
        raise ValueError("ambiguous timestamp")
    changed = {}
    for uid, arms in routes.items():
        f, h = (arms[a]['times'] for a in 'FH')
        if any(len(x) != 16 or x != sorted(set(x)) or not set(x) <= owner.keys() for x in (f, h)):
            raise ValueError(f"bad views for {uid}")
        if f != h:
            changed[uid] = dict(added=sorted(set(h)-set(f)), removed=sorted(set(f)-set(h)),
                                new_clips=sorted({owner[t] for t in h}-{owner[t] for t in f}))
    return dict(clips=len(clips), scenes=len(spans), singletons=sum(b-a == 1 for a,b in spans),
                clips_with_mentions=sum(bool(c['entities']) for c in clips),
                questions=len(routes), changed=len(changed), differences=changed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    d = args.root
    if args.preflight:
        print(json.dumps(dict(preflight=audit(read(d/'memory.json'), read(d/'routes.json')))))
        return
    plans = checked(d/'plan.json', read(d/'prepared.json')['plan'])
    streams = read(d/'seal.json')['streams']
    cohort = Path(read(d/'design.json')['cohort'])
    questions = checked(cohort/'cohort.json', read(cohort/'cohort_seal.json')['cohort'])
    if (questions.keys() != plans.keys() or len(plans) != 276 or
            {r['key'] for r in questions.values()} != streams.keys()):
        raise ValueError("cohort mismatch")
    report = {}
    for key, digest in streams.items():
        routes = {}
        for uid, q in questions.items():
            if q['key'] != key:
                continue
            plan = plans[uid]
            if (plan['source'] != digest or plan['key'] != key or plan['question'] != q['question']
                    or any(plan[a] != plan['routes'][a]['times'] for a in 'FH')):
                raise ValueError(f"inconsistent plan for {uid}")
            routes[uid] = plan['routes']
        report[key] = audit(checked(d/key/'sealed.json', digest), routes)
    limit = sum(v['changed'] for v in report.values())
    print(json.dumps(dict(videos=report, max_net_vs_flat=limit, impossible_vs_flat=limit < 6)))


if __name__ == '__main__':
    main()
