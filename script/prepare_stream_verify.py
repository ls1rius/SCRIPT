"""Freeze a label-free support audit before inference."""
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script_core.stream_scene_score import mentions


def rank(category, identifier):
    return hashlib.sha256(f'check-1214/{category}/{identifier}'.encode()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def plan(d):
    cfg=read(d/'design.json')
    src=Path(cfg['source'])
    prior=read(src/'design.json')
    seal=read(src/'seal.json')
    assert read(src/'control/queue_status.json')['state']=='complete'
    (d/'frames').mkdir()
    items=[]
    for key in prior['keys']:
        p=src/key/'sealed.json'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==seal['streams'][key]
        pool=[]
        for row in read(p)['segments']:
            if row['index'] in (0,7):
                continue
            valid=[m for m in mentions(key,row) if len(m['frames'])==1]
            if not valid:
                continue
            m=min(valid,key=lambda x:rank('event',x['mention']))
            t=m['frames'][0]['ms']
            other=min(row['frames'],key=lambda r:(-abs(r['ms']-t),r['ms']))
            assert t!=other['ms']
            pool.append(dict(key=key,source=m,clip=row['index'],cited=m['frames'][0],far=other,
                             candidates=row['frames'],claim=m['entity']+' | '+m['description']))
        selected=sorted(pool,key=lambda x:rank('clip',key+'/'+str(x['clip'])))[:24]
        assert len(selected)==24
        tape=Path(prior['source'])/'tapes'/key
        with tape.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==prior['streams'][key]['sha']
            for j,x in enumerate(selected):
                x['shift']=selected[(j+12)%24]['cited']
                x['id']=len(items)
                x['path']=str(tape)
                for arm in ('far','cited'):
                    r=x[arm]
                    f.seek(r['offset'])
                    buf=f.read(r['size'])
                    assert hashlib.sha256(buf).hexdigest()==r['jpeg_sha']
                    with (d/'frames'/f"{x['id']}-{arm}.jpg").open('xb') as out:
                        out.write(buf)
                items.append(x)
    with (d/'plan.json').open('x') as f:
        json.dump(items,f,ensure_ascii=False,indent=2)


if __name__=='__main__':
    plan(Path(sys.argv[1]))
