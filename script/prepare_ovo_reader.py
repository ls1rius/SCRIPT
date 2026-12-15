"""Create isolated, prefix-checked reader requests without answer keys."""
from pathlib import Path
from fractions import Fraction
import sys
import time
import hashlib
from collections import defaultdict
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script.stream_ovo_gap import sha,put,read,frames
from script_core.stream_support import support


def select(decision):
    sims=decision['similarities']
    n=decision['n']
    assert n==len(sims) and n>=1 and decision['full']==support(sims)
    k=min(4,(n+3)//4)
    ranked=sorted(range(n),key=lambda i:(-sims[i],i))
    sparse=[i for i in ranked if i%4==0][:k]
    pair=sorted(decision['full']['evidence'],key=lambda i:(-sims[i],i))
    enhanced=(pair+[i for i in ranked if i not in pair])[:k]
    trigger=decision['full']['missing']
    views=dict(S=sorted(sparse),D=sorted(ranked[:k]),P=sorted(enhanced),T=[])
    assert all(len(set(views[a]))==k and max(views[a])<n for a in 'SDP')
    aliases={}
    for arm,v in views.items():
        aliases[arm]=next(a for a,w in views.items() if w==v)
    aliases['G']=aliases['P' if trigger else 'S']
    return dict(k=k,trigger=trigger,reason=decision['full']['reason'],views=views,aliases=aliases)


def prepare(root,mode):
    start=time.monotonic()
    assert mode in ('dev','test')
    base=Path(read(root/'design.json')['source'])
    config=read(base/'design.json')
    src=base/mode
    media=Path(config['media']) if mode=='dev' else base/'test_media'
    manifest=read(media/'manifest.json')
    for name,h in read(src/'seal.json').items():
        assert sha(src/name)==h
    videos=read(src/'vision.json')
    routing=read(src/'routing.json')
    prompts={v['uid']:v for v in read(src/'queries.json')}
    assert len(routing)==len(prompts)==len(set(x['uid'] for x in routing))
    plan={}
    required=defaultdict(set)
    for x in routing:
        u=x['uid']
        q=prompts[u]
        assert q['video']==x['video'] and q['cut']==x['cut']
        policy=select(x['decision'])
        required[q['video']].update(j for v in policy['views'].values() for j in v)
        plan[str(u)]=dict(**q,**policy,n=x['decision']['n'])
    d=root/mode
    d.mkdir()
    put(d/'selection.json',plan)
    raw=Path(config['prior'])/'raw.json'
    assert sha(raw)=='dc4a90daf26764dc8ab8b228ea4af864ba2ea50c2833ead8c9af6573f78ccf97'
    inputs={str(r['id']):(r['question'],r['options']) for r in read(raw) if str(r['id']) in plan}
    assert inputs.keys()==plan.keys()
    for uid,r in plan.items():
        question,opts=inputs[uid]
        assert question==r['text'] and 2<=len(opts)<=8 and all(isinstance(o,str) for o in opts)
        r['options']=opts
    assert set(required)==set(videos)
    images=d/'images'
    images.mkdir()
    archive={}
    for key,needed in sorted(required.items()):
        tick=time.monotonic()
        path=media/manifest[key]['local']
        meta=src/(path.stem+'.json')
        assert sha(meta)==videos[key]
        info=read(meta)
        assert sha(path)==info['video_sha']==manifest[key]['video_sha']
        for r in plan.values():
            if r['video']==key:
                allowed=[j for j,f in enumerate(info['frames']) if Fraction(f['t'])<Fraction(r['cut'])]
                assert list(range(r['n']))==allowed
        saved={}
        for j,(im,rec) in enumerate(frames(path)):
            if j in needed:
                rec['size']=list(rec['size'])
                assert info['frames'][j]==rec
                dest=images/f'{path.stem}-{j}.png'
                resized=im.resize((448,252),Image.Resampling.LANCZOS)
                with dest.open('xb') as f:
                    resized.save(f,format='PNG')
                saved[str(j)]=dict(source=rec,sha=sha(dest),name=dest.name,bytes=dest.stat().st_size)
            if j==max(needed):
                break
        assert set(map(int,saved))==needed
        archive[key]=dict(views=saved,decoded=j+1,seconds=time.monotonic()-tick,source=info['video_sha'])
    put(d/'archive.json',archive)
    put(d/'requests.json',plan)
    put(d/'seal.json',dict(questions=len(plan),videos=len(videos),seconds=time.monotonic()-start,
        prior=sha(src/'seal.json'),sha={p.name:sha(p) for p in d.glob('*.json')}))
    print(mode,len(plan),len(archive),sum(len(v['views']) for v in archive.values()))


if __name__=='__main__':
    prepare(Path(sys.argv[1]),sys.argv[2])
