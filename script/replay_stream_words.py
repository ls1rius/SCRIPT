"""Offline counterfactual replay on sealed word crops. No publication."""
from dataclasses import asdict
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from write_stream_ocr import read,save,sha
from script_core.stream_revision import History, Observation


def norm(s):
    return re.sub('[^a-z0-9]','',s.lower())


def audit(row,new):
    path=Path(row['source'])
    assert sha(path)==row['receipt']
    meta=read(path)['input']
    t=meta['ms']
    old=Observation(str(path)+'#'+str(row['line']),row['key'],str(t),str(row['box']),row['word'],t,t+1,t+1)
    h=History()
    h.observe(old)
    snap=h.snapshot(t+1)
    proposal=Observation(row['crop'],old.scene,old.event,old.entity,new,t,t+1,t+2)
    ev=h.observe(proposal,replay=True)
    h.decide(0,ev,'unresolved',t+2)
    assert h.current(t+2)=={0:old}
    v=h.decide(0,ev,'misread',t+3)
    assert h.current(t+3)=={v:proposal}
    h.undo(v,t+4)
    assert list(h.current(t+4).values())==[old] and h.snapshot(t+1)==snap
    return [[asdict(x) for x in seq] for seq in h.snapshot(t+4)]


def main(d):
    truth=read(d/'blind.json')
    rows=read(d/'manifest.json')
    assert sorted(list(map(int,truth['labels']))+truth['ambiguous']+truth['no_visible_word'])==list(range(len(rows)))
    (d/'replay').mkdir(exist_ok=True)
    for r in rows:
        i=r['id']
        image=d/'crops'/f'{i:02}.png'
        assert sha(image)==r['crop']
        base=Path(r['source']).parents[1]/'assets/usr'
        env=dict(os.environ,OMP_THREAD_LIMIT='1',CUDA_VISIBLE_DEVICES='',
                 LD_LIBRARY_PATH=str((base/'lib/x86_64-linux-gnu').resolve()),
                 TESSDATA_PREFIX=str((base/'share/tesseract-ocr/5/tessdata').resolve()))
        cmd=[str(base/'bin/tesseract'),str(image),'stdout','-l','eng','--psm','8','tsv']
        path=d/'replay'/f'{i:02}.json'
        if not path.exists():
            start=time.monotonic()
            proc=subprocess.run(cmd,env=env,capture_output=True,text=True)
            save(path,dict(command=cmd,stdout=proc.stdout,stderr=proc.stderr,code=proc.returncode,
                           seconds=time.monotonic()-start,crop=r['crop']))
        result=read(path)
        assert result['command']==cmd and result['crop']==r['crop'] and result['code']==0
        words=[line.split('\t') for line in result['stdout'].splitlines() if line.startswith('5\t')]
        new=' '.join(v[-1] for v in words)
        old=norm(r['word'])
        candidate=norm(new) or old
        low=r['conf']<70
        accept=low and len(words)==1 and float(words[0][-2])>=90
        label=truth['labels'].get(str(i))
        r.update(seconds=result['seconds'],original=old,always=candidate,selective=candidate if accept else old,
                 label=norm(label) if label else None,low=low,raw=new,confidence=[float(v[-2]) for v in words])
        if candidate!=old:
            r['simulated_history']=audit(r,new)
    save(d/'traces.json',rows)
    summary={}
    for key in sorted({r['key'] for r in rows}):
        batch=[v for v in rows if v['key']==key]
        valid=[v for v in batch if v['label']]
        out=summary[key]=dict(n=len(batch),valid=len(valid),low=sum(v['low'] for v in batch),
                              blank=sum(v['id'] in truth['no_visible_word'] for v in batch))
        for arm in ('original','always','selective'):
            changed=[v for v in batch if v[arm]!=v['original']]
            gain=[v['id'] for v in changed if v[arm]==v['label']]
            loss=[v['id'] for v in changed if v['original']==v['label']]
            unknown=[v['id'] for v in changed if not v['label']]
            calls=[v for v in batch if arm=='always' or (arm=='selective' and v['low'])]
            out[arm]=dict(correct=sum(v[arm]==v['label'] for v in valid),gain=gain,loss=loss,unknown=unknown,
                          worst_net=len(gain)-len(loss)-len(unknown),calls=len(calls),seconds=sum(v['seconds'] for v in calls))
    save(d/'report.json',summary)
    print(summary)


if __name__=='__main__':
    main(Path(sys.argv[1]))
