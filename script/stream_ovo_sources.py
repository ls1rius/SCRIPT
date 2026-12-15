"""Index a pinned multipart tar with bounded range reads, no path extraction."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time


def read(path):
    return json.loads(path.read_text())


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def fetch(d, cfg, offset, size):
    chunks=[]
    remaining=size
    for j,total in enumerate(cfg['parts']):
        if offset>=total:
            offset-=total
            continue
        n=min(total-offset,remaining)
        path=d/'transfer.part'
        headers=d/'transfer.headers'
        url=('https://huggingface.co/datasets/JoeLeelyf/OVO-Bench/resolve/'
             +cfg['revision']+'/src_videos.tar.parta'+chr(97+j))
        for attempt in range(4):
            try:
                subprocess.run(['curl','-fsSL','--max-time','180','--max-filesize',str(max(n,65536)),
                                '--range',f'{offset}-{offset+n-1}','-D',str(headers),url,'-o',str(path)],
                               check=True)
                ranges=[v.split(':',1)[1].strip() for v in headers.read_text().splitlines()
                        if v.lower().startswith('content-range:')]
                if ranges[-1:]!=[f'bytes {offset}-{offset+n-1}/{total}'] or path.stat().st_size!=n:
                    raise ValueError('incorrect range response')
                chunks.append(path.read_bytes())
                break
            except (ValueError,subprocess.CalledProcessError) as exc:
                print('retry',j,offset,attempt,type(exc).__name__,flush=True)
                if attempt==3:
                    raise
                time.sleep(3*2**attempt)
            finally:
                headers.unlink(missing_ok=True)
                path.unlink(missing_ok=True)
        remaining-=n
        if not remaining:
            return b''.join(chunks)
        offset=0
    raise ValueError('archive bounds')


def header(buf, offset):
    assert len(buf)==512
    info=tarfile.TarInfo.frombuf(buf,'utf-8','strict')
    if info.size<0:
        raise ValueError('invalid size')
    return dict(offset=offset,name=info.name.removeprefix('./src_videos/'),
                size=info.size,regular=info.isfile(),sha=sha(buf))


def index(d):
    cfg=read(d/'design.json')
    prior=Path(cfg['source'])
    assert read(prior/'design.json')['revision']==cfg['revision']
    groups={k:v for k,v in read(prior/'blind.json').items() if k.startswith('OpenEQA/')}
    dev={k for k,x in groups.items() if x['bucket']==0}
    assert len(dev)==4 and len(groups)==30
    scans={Path(k).stem.split('-hm3d-')[-1] for k in groups}
    assert len(scans)==len(groups)
    (d/'headers').mkdir(exist_ok=True)
    offset=0
    found={}
    with (d/'index.jsonl').open('a') as f:
        for i in range(3000):
            p=d/'headers'/f'{offset}.tarhead'
            if not p.exists():
                old=prior/p.name
                buf=old.read_bytes() if old.is_file() else fetch(d,cfg,offset,512)
                if not buf.strip(b'\0'):
                    break
                rec=header(buf,offset)
                with p.open('xb') as out:
                    out.write(buf)
                print(json.dumps(rec),file=f,flush=True)
            else:
                rec=header(p.read_bytes(),offset)
            name=rec['name']
            if name in groups:
                assert name not in found and rec['regular']
                found[name]=rec
                if name in dev:
                    assert 0<rec['size']<=512*2**20
                    target=d/Path(name).name
                    if not target.exists():
                        buf=fetch(d,cfg,offset+512,rec['size'])
                        tmp=target.with_suffix('.partial')
                        tmp.write_bytes(buf)
                        os.replace(tmp,target)
                    assert target.stat().st_size==rec['size']
                    rec.update(local=target.name,video_sha=sha(target.read_bytes()))
                print('found',len(found),name in dev,flush=True)
                if len(found)==len(groups):
                    break
            offset+=512+((rec['size']+511)//512)*512
    assert found.keys()==groups.keys()
    with (d/'manifest.json').open('x') as f:
        json.dump(found,f,indent=2)

if __name__=='__main__':
    index(Path(sys.argv[1]))
