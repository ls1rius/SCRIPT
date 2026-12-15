"""Extract QA-blind LVBench audio from the same immutable sources as the video tapes."""
from pathlib import Path
import json
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path,value):
    with path.open('x') as f:
        json.dump(value,f)


def audio_record(movie, out):
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries',
        'stream=index,codec_type,codec_name,start_time,duration,time_base','-of','json',str(movie)]))
    streams=probe['streams']
    video=next(s for s in streams if s['codec_type']=='video')
    audio=[s for s in streams if s['codec_type']=='audio']
    if not audio:
        return dict(state='no audio track',streams=streams)
    first=audio[0]
    subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-threads','2','-i',str(movie),
        '-map','0:a:0','-vn','-ac','1','-ar','16000','-f','s16le',str(out)],check=True)
    assert out.stat().st_size>0 and out.stat().st_size%2==0
    samples=out.stat().st_size//2
    offset=None
    if 'start_time' in video and 'start_time' in first:
        offset=float(first['start_time'])-float(video['start_time'])
    duration_error=samples/16000-float(first['duration']) if 'duration' in first else None
    usable=(offset is not None and duration_error is not None and abs(duration_error)<0.15)
    return dict(state='decoded' if usable else 'check timing',streams=streams,
                audio_minus_video=offset,duration_error=duration_error,samples=samples,pcm=sha(out))


def run(d):
    cfg=read(d/'design.json')
    manifest=Path(cfg['manifest'])
    members=read(manifest/'members.json')
    archives=read(manifest/'archives.json')
    banks=read(Path(cfg['materials'])/'banks.json')
    pilot=read(Path(cfg['pilot'])/'banks.json')
    keys=sum(members.values(),[])
    assert len(set(keys))==len(keys)==103 and set(keys)==set(banks)
    assert len(pilot)==20 and pilot.keys()<=banks.keys()
    files=d/'audio'
    files.mkdir(exist_ok=True)
    def log(state,**kw):
        data=dict(at=time.strftime('%F %T'),pid=os.getpid(),state=state,**kw)
        print(json.dumps(data),flush=True)
        tmp=d/'status.next'
        tmp.write_text(json.dumps(data))
        os.replace(tmp,d/'status.json')
    parts=[]
    for part,names in members.items():
        path=Path(cfg['local'])/(part+'.zip.part')
        parts.append((not path.exists(),part,path,sorted(set(names)-pilot.keys())))
    sealed={}
    for remote,part,path,names in sorted(parts):
        meta=archives[part]
        todo=[]
        for k in names:
            rec=files/(k+'.json')
            if rec.exists():
                x=read(rec)
                assert x['key']==k and x['archive_sha']==meta['sha256'] and x['tape_sha']==banks[k]['tape_sha']
                if x['state']!='no audio track':
                    assert x['pcm']==sha(files/(k+'.pcm'))
                sealed[k]=sha(rec)
            else:
                todo.append(k)
        if not todo:
            continue
        if shutil.disk_usage(d).free < 3*meta['size']+4*2**30:
            raise OSError('insufficient staging space')
        if remote:
            path=d/(part+'.zip.part')
            if not path.exists() or path.stat().st_size<meta['size']:
                log('fetching',part=part,completed=len(sealed),size=meta['size'])
                subprocess.run(['curl','-fsSL','--retry','5','--connect-timeout','30',
                    '--speed-limit','1024','--speed-time','120','-C','-',cfg['url']+meta['path'],'-o',str(path)],check=True)
        log('checking',part=part,completed=len(sealed))
        assert path.stat().st_size==meta['size'] and sha(path)==meta['sha256']
        with zipfile.ZipFile(path) as z:
            movies={Path(p).stem:p for p in z.namelist() if p.lower().endswith('.mp4')}
            assert set(movies)==set(members[part]) and len(movies)==sum(p.lower().endswith('.mp4') for p in z.namelist())
            for k in todo:
                log('extracting',part=part,key=k,completed=len(sealed))
                with tempfile.TemporaryDirectory(dir=d) as work:
                    movie=Path(work)/'movie.mp4'
                    with z.open(movies[k]) as src,movie.open('xb') as target:
                        shutil.copyfileobj(src,target,2**20)
                    assert movie.stat().st_size==z.getinfo(movies[k]).file_size
                    pcm=Path(work)/'audio.pcm'
                    result=audio_record(movie,pcm)
                    if pcm.exists():
                        target=files/(k+'.pcm')
                        if target.exists():
                            assert sha(target)==result['pcm']
                        else:
                            pcm.rename(target)
                    rec=files/(k+'.json')
                    save(rec,dict(key=k,archive=part,archive_sha=meta['sha256'],member=movies[k],
                                  movie_sha=sha(movie),tape_sha=banks[k]['tape_sha'],**result))
                    sealed[k]=sha(rec)
        if remote:
            # Only the transient copy created in this run, after verified extraction.
            assert path.parent==d and all(k in sealed for k in names)
            path.unlink()
    assert set(sealed)==set(banks)-set(pilot)
    save(d/'seal.json',sealed)
    log('complete',completed=len(sealed))


if __name__=='__main__':
    run(Path(sys.argv[1]))
