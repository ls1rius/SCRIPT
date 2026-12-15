"""Build and audit disjoint HAVEN index parts from closed per-video observations."""
from pathlib import Path
import json
import math
import sys

from script.audit_haven_probe import check_seal
from script.audit_haven_writer import verify_video
from script.freeze_haven_stage import remaining
from script.run_haven_stage import checked, index_all, leased, read, save, sha, verify
from script_core.haven_tools import build_index


def partition(d):
    spec=read(d/'design.json')
    pilot=Path(spec['pilot'])
    keys=list(read(pilot/'banks.json'))
    extra=list(remaining(Path(spec['materials']),pilot))
    groups=[keys[:5],keys[5:],extra[:20],extra[20:40],extra[40:60],extra[60:]]
    assert len(set().union(*groups))==sum(map(len,groups))==103
    save(d/'groups.json',dict(groups=groups,writer=sha(pilot/'writer.sha'),
        materials=sha(Path(spec['materials'])/'seal.json'),model=read(pilot/'design.json')['model']))


def sources(d,i):
    verify(d,'inputs.sha')
    spec=read(d/'design.json')
    splits=read(d/'groups.json')
    root=Path(spec['pilot' if i<2 else 'extension'])
    verify(root,'writer.sha')
    pilot=Path(spec['pilot'])
    assert sha(pilot/'writer.sha')==splits['writer']
    assert read(root/'design.json')['model']==splits['model']
    for f in (pilot/'runtime').rglob('*.py'):
        assert sha(f)==sha(root/'runtime'/f.relative_to(pilot/'runtime'))
    mats=Path(spec['materials'])
    seal=checked(mats,'seal.json',splits['materials'])
    banks=checked(mats,'banks.json',seal['banks.json'])
    completed=set()
    with (root/'control/history.jsonl').open() as f:
        for line in f:
            if line.endswith('\n'):
                event=json.loads(line)
                if event['state']=='sealed':
                    completed.add(event['video'])
    records={}
    for key in splits['groups'][i]:
        assert key in completed
        digest=sha(root/key/'sealed.json')
        verify_video(root,key,digest,banks[key])
        records[key]=(root,digest,banks[key])
    return dict(spec,model=splits['model']),records


def replay(folder,memory,proc):
    expected=check_seal(folder,'seal.json')
    consumed={'index.json'}
    count=0
    def generate(prompt):
        nonlocal count
        tag='summary-'+str(count)
        count+=1
        ip,op=tag+'.input.json',tag+'.output.json'
        consumed.update([ip,op])
        x,y=read(folder/ip),read(folder/op)
        text=proc.apply_chat_template([dict(role='user',content=[dict(type='text',text=prompt)])],
                                      tokenize=False,add_generation_prompt=True)
        ids=proc(text=[text],return_tensors='pt').input_ids.tolist()
        assert x==dict(text=text,ids=ids,frames=[],limit=160,tokens=len(ids[0]))
        assert 0<len(y['ids'])<=160 and math.isfinite(y['seconds']) and y['seconds']>0
        assert y['value']==proc.tokenizer.decode(y['ids'],skip_special_tokens=True)
        return y['value']
    idx=build_index(memory,generate)
    assert idx==read(folder/'index.json') and consumed==expected
    kinds=[r['kind'] for r in idx['records'].values()]
    return dict(calls=count,**{k:kinds.count(k) for k in ('global','scene','clip','entity','section')})


def audit(d,i):
    from transformers import AutoProcessor
    spec,records=sources(d,i)
    out=d/str(i)
    assert read(out/'control/queue_status.json')['state']=='complete'
    done=read(out/'done.json')
    assert records.keys()==done['streams'].keys()
    proc=AutoProcessor.from_pretrained(spec['model'],local_files_only=True)
    results={}
    for key,(root,digest,_) in records.items():
        item=done['streams'][key]
        assert item['memory']==digest and item['seal']==sha(out/key/'seal.json')
        r=replay(out/key,checked(root/key,'sealed.json',digest),proc)
        assert r['calls']==item['calls']
        results[key]=r
    save(out/'audit.json',dict(done=sha(out/'done.json'),records=results))
    print(results)


if __name__=='__main__':
    d=Path(sys.argv[1])
    if sys.argv[2:] == ['partition']:
        partition(d)
    elif sys.argv[2]=='audit':
        audit(d,int(sys.argv[3]))
    elif sys.argv[2]=='build' and sys.argv[4:]==['--gpu','01']:
        i=int(sys.argv[3])
        spec,records=sources(d,i)
        out=d/str(i)
        out.mkdir()
        save(out/'inputs.json',{k:v[1] for k,v in records.items()})
        leased(out,'01',spec['lease_mib'],lambda status:index_all(out,spec,records,status))
    else:
        raise ValueError('expected partition, build or audit')
