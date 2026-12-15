"""Replay retired wording only as a pointer to an active source."""
from dataclasses import asdict
from pathlib import Path
import sys
import numpy as np
from write_stream_ocr import read,save,sha
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script_core.stream_pointer_view import Candidate,route


def query(d):
    cfg=read(d/'design.json')
    src,prof,fmt=map(Path,[cfg['prior'],cfg['profiles'],cfg['format']])
    direct=read(src/'routes.json')
    views=read(prof/'routes.json')
    text=read(fmt/'orders.json')
    out={}
    for key,h in read(src/'seal.json').items():
        assert sha(src/(key+'.json'))==h
        bank=read(src/(key+'.json'))
        folder=Path(read(src/'design.json')['source'])/key
        assert sha(folder/'mentions.json')==bank['source']
        mentions=read(folder/'mentions.json')['mentions']
        n=len(mentions)
        history=bank['histories']['combined']
        version={k:v[0] for k,v in history['selected'].items()}
        active={}
        for event in history['history'][1]:
            if event['reason']=='unresolved':continue
            fact=event['fact']
            active[fact['event']]=fact['description']
        assert active=={r['mention']:r['original'] for r in bank['rows']}
        scored=np.load(prof/(key+'.npz'))['aligned']
        for j,row in enumerate(bank['rows']):
            event=history['history'][1][24+j]
            assert event['previous']==j
            if event['reason']=='misread':
                assert event['fact']['description']==bank['texts'][version[row['mention']]]
                assert event['fact']['source'].split('#')[0]==row['jpeg']
        for uid,r in direct.items():
            if r['key']!=key:continue
            out[uid]={}
            for style in ('raw','plain'):
                for backend in ('text','aligned'):
                    if backend=='text':
                        x,y=np.array(r['similarities']),np.array(text[uid]['modified'])
                        prev=text[uid]['variants'][style]
                    else:
                        x,y=np.split(scored[views[uid]['index']],2)
                        prev=views[uid]['aligned'][style]
                    sim=x if style=='raw' else np.r_[y[:n],x[n:]]
                    rows=[]
                    for i,m in enumerate(mentions):
                        idx=version.get(m['mention'],i)
                        for f in m['frames']:
                            rows.append(Candidate(f['ms'],f['jpeg_sha'],idx,sim[i],sim[idx],i!=idx))
                    original=[t for t,_ in prev['original'][:16]]
                    restored=[Candidate(f['ms'],f['jpeg_sha'],i,sim[i],sim[i],False)
                              for i,m in enumerate(mentions) for f in m['frames']]
                    assert [v.ms for v in route(restored)]==original
                    assert all(e['reason']=='undo' for e in history['history'][1][48:])
                    record=out[uid][backend+'_'+style]={p:[t for t,_ in prev[p][:16]] for p in ('original','combined','append')}
                    valid={(c.ms,c.jpeg,c.version) for c in rows}
                    for name,protected in [('aliases',0),('guarded',12)]:
                        items=route(rows,protected=protected)
                        assert all((v.ms,v.jpeg,v.version) in valid for v in items)
                        assert [v.ms for v in items[:protected]]==original[:protected]
                        record[name]=[asdict(v) for v in items]
    save(d/'read.json',out)
    save(d/'seal.json',dict(sha=sha(d/'read.json')))


def report(d):
    assert sha(d/'read.json')==read(d/'seal.json')['sha']
    out=read(d/'read.json')
    cases=read(Path(read(d/'design.json')['prior'])/'report.json')['cases']
    summary={}
    for name in next(iter(out.values())):
        stats=summary[name]={}
        for p in ('original','combined','append','aliases','guarded'):
            s=stats[p]=dict(hits=[],changed=[],overlap_old=0,overlap_current=0,verify=0)
            for uid,arms in out.items():
                r=arms[name]
                iv=cases[uid]['interval']
                if p in ('aliases','guarded'):
                    s['verify']+=sum(v['verify_retired'] for v in r[p])
                    ts={v['ms'] for v in r[p]}
                else:ts=set(r[p])
                if ts!=set(r['original']):s['changed'].append(uid)
                if any(iv[0]*1000<=t<iv[1]*1000 for t in ts):s['hits'].append(uid)
                s['overlap_old']+=len(ts&set(r['original']))
                s['overlap_current']+=len(ts&set(r['combined']))
        print(name,[(p,len(v['hits']),v['overlap_old'],v['verify']) for p,v in stats.items()])
    ok=all(set(v['original']['hits'])<set(v['guarded']['hits']) and v['guarded']['changed'] for v in summary.values())
    save(d/'report.json',dict(summary=summary,passed=bool(ok)))


if __name__=='__main__':{'query':query,'report':report}[sys.argv[2]](Path(sys.argv[1]))
