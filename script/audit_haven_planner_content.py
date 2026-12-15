"""Post-hoc literal example copying diagnostic. Changes no inference or primary gates."""
import sys
from pathlib import Path
from collections import Counter
from script.run_haven_paired import read,checked,save,sha


def inspect_request(trace):
    if 'event' not in trace:
        return {}
    request=trace['event']['request']
    return dict(action=request['action'],
                copied_query=request.get('query','').strip().lower()=='short search phrase',
                copied_gap=request.get('gap','').strip().lower() in ('missing fact','reason'))


def audit(d):
    run=Path(read(d/'design.json')['run'])
    seal=read(run/'report-seal.json')
    done=checked(run,'done.json',seal['done.json'])
    rows=checked(run,'cases.json',seal['cases.json'])
    assert done['seals'].keys()==rows.keys() and len(rows)==76
    result={}
    for u,r in rows.items():
        folder=run/u
        files=checked(folder,'seal.json',done['seals'][u])
        steps=[]
        for i in range(10):
            name=f'step-{i}.trace.json'
            if name not in files:
                break
            trace=checked(folder,name,files[name])
            if 'event' in trace:
                steps.append(inspect_request(trace))
        assert len(steps)==r['actions']
        result[u]=dict(steps=steps,stop=r['stop'],delta=r['delta'])
    all_steps=[s for row in result.values() for s in row['steps']]
    report=dict(actions=Counter(s['action'] for s in all_steps),
        copied_query=sum(s['copied_query'] for s in all_steps),
        copied_gap=sum(s['copied_gap'] for s in all_steps),
        with_actions=sum(bool(r['steps']) for r in result.values()),
        only_placeholder_queries=sum(bool(r['steps']) and all(s['copied_query'] for s in r['steps'])
                                     for r in result.values()),
        with_nonplaceholder_action=sum(any(not s['copied_query'] for s in r['steps']) for r in result.values()),
        repeat_stops=sum(r['stop']=='duplicate request' for r in result.values()))
    save(d/'cases.json',result)
    save(d/'report.json',report)
    save(d/'seal.json',dict(report=sha(d/'report.json'),cases=sha(d/'cases.json'),source=sha(run/'report-seal.json')))
    print(report)


if __name__=='__main__':
    audit(Path(sys.argv[1]))
