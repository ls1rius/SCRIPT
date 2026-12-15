"""Fetch only unobserved evaluation scan members from the verified tar index."""
import json
import os
import shutil
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script.stream_ovo_sources import fetch,header,sha,read


def collect(root):
    cfg=read(root/'design.json')
    src=Path(cfg['media'])
    prior=Path(cfg['prior'])
    assert (root/'dev/report.json').exists()
    meta=read(src/'design.json')
    manifest=read(src/'manifest.json')
    groups=read(prior/'blind.json')
    assert sorted(manifest)==sorted(k for k in groups if k.startswith('OpenEQA/'))
    dev=read(root/'dev/vision.json')
    assert set(dev)=={k for k in manifest if groups[k]['bucket']==0}
    holdout={k:v for k,v in manifest.items() if k not in dev}
    assert len(holdout)==26
    assert len({Path(k).stem.split('-hm3d-')[-1] for k in manifest})==30
    dest=root/'test_media'
    dest.mkdir(exist_ok=True)
    size=sum(r['size'] for r in holdout.values())
    print('bytes',size,flush=True)
    assert shutil.disk_usage(dest).free>size+20*2**30
    for key,r in sorted(holdout.items()):
        assert r==header((src/'headers'/f"{r['offset']}.tarhead").read_bytes(),r['offset'])
        assert r['name']==key and r['regular'] and 0<r['size']<=512*2**20
        target=dest/Path(key).name
        receipt=target.with_suffix('.json')
        if not target.exists():
            tick=time.monotonic()
            buf=fetch(dest,meta,r['offset']+512,r['size'])
            tmp=target.with_suffix('.partial')
            tmp.write_bytes(buf)
            with receipt.open('x') as f:
                json.dump(dict(sha=sha(buf),seconds=time.monotonic()-tick,source=r),f)
            os.replace(tmp,target)
        rec=read(receipt)
        assert rec['source']==r and rec['sha']==sha(target.read_bytes()) and target.stat().st_size==r['size']
        r.update(local=target.name,video_sha=rec['sha'])
        print(key,r['size'],flush=True)
    with (dest/'manifest.json').open('x') as f:
        json.dump(holdout,f,indent=2)


if __name__=='__main__':
    collect(Path(sys.argv[1]))
