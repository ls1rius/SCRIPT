"""Seal one native-rate bracket per branch without QA data."""
from execute_twin_early import Path, Fraction, sys, cv2, np, clip, sha, save, read, time, json


def decide(seq):
    steps=np.abs(np.diff(seq[:,:196].astype(int),axis=0)).mean(axis=(1,2)).tolist()
    j=int(np.argmax(steps))
    c=steps[j]/sum(steps) if sum(steps) else 0.
    return dict(steps=steps,concentration=c,ticks=dict(X=0,pre=j,post=j+1,
                middle=3,late=5,confident=j if c>=.6 else 0))


def inventory(cfg):
    bank={}
    for root in map(Path,cfg['panels']):
        ref=Path(read(root/'design.json')['reference'])
        rows=read(ref/'review/rows.json')
        for key,v in read(root/'seal.json').items():
            for idx,x in v['scores'].items():
                row=rows[int(idx)]
                assert row['key']==key
                if row['peak']!=0:continue
                times=v['clocks'][x['lo']:x['hi']+1]
                bank[key]=(root/f'{idx}.npy',x['sha'],times,v['source']['sha'])
    for name in ['prior','geometry']:
        for file in Path(cfg[name]).glob('twinpast_*-0.json'):
            r=read(file)
            if 'sha' not in r:continue
            original=r if name=='prior' else read(Path(r['prior']))
            path=Path(r['file']) if name=='prior' else file.with_suffix('.npy')
            if r['key'] in bank:
                assert bank[r['key']][1]==r['sha']
            bank[r['key']]=(path,r['sha'],r['pts'],original['source']['sha'])
    return bank


def run(d):
    cv2.setNumThreads(1)
    cfg=read(d/'design.json')
    src=Path(cfg['source'])
    bank=inventory(cfg)
    sources={r['group']+'_'+Path(r['path']).stem:r for r in
             map(json.loads,Path(cfg['sources']).read_text().splitlines())}
    out={}
    for key,v in read(Path(cfg['plan'])).items():
        receipt=d/f'{key}.json'
        lo,hi=[Fraction(v['ordinals'][m],4) for m in v['links'][0]]
        other=Fraction(v['ordinals'][v['links'][1][1]],4)
        image_file=src/'7b/frames'/(key+'.npy')
        assert sha(image_file)==v['sha']
        images=np.load(image_file)
        source=sources[key]
        elapsed=None
        if key in bank:
            path,digest,pts,origin=bank[key]
            assert sha(path)==digest and origin==source['sha']
            seq=np.load(path)
        else:
            original=Path(source['path'])
            assert sha(original)==source['sha']
            tic=time.monotonic()
            pts,seq=clip(original,lo,hi,hi)
            elapsed=time.monotonic()-tic
            path=d/f'{key}.npy'
            with path.open('xb') as f:np.save(f,seq)
        assert [Fraction(p[0])*Fraction(p[1]) for p in pts[-7:]]==[lo+Fraction(i,24) for i in range(7)]
        assert len(seq)==7
        for m,f in zip(v['links'][0],(seq[0],seq[-1])):
            assert np.array_equal(images[m],cv2.cvtColor(f,cv2.COLOR_YUV2RGB_I420))
        tic=time.monotonic()
        result=decide(seq)
        compute=time.monotonic()-tic
        choices={p:sorted([float(other),float(lo+Fraction(j,24))]) for p,j in result['ticks'].items()}
        save(receipt,dict(**result,key=key,source=source,pts=pts,path=str(path),sha=sha(path),
                          images=v['sha'],other=float(other),times=choices,seek=elapsed,compute=compute))
        out[key]=sha(receipt)
    assert len(out)==284
    save(d/'seal.json',out)


if __name__=='__main__':
    run(Path(sys.argv[1]))
