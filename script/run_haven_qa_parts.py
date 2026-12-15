"""Schedule the frozen question loop by disjoint sealed source groups."""
import argparse
import fcntl
from pathlib import Path
import time
import shutil

from script.audit_haven_probe import check_seal
from script.run_haven_stage import (checked,read,save,sha,verify,stage_spec,questions,inventory,
    leased,load_model,embedder,replay_packets,Search,completion,execute)


def group_jobs(groups,bank,jobs,i):
    keys=[k for g in groups for k in g]
    if len(keys)!=len(set(keys)) or set(keys)!=set(bank) or {q['key'] for q in jobs.values()}!=set(keys):
        raise ValueError('invalid source partition')
    subset={u:q for u,q in jobs.items() if q['key'] in groups[i]}
    if any(set(q)!={'key','question'} for q in subset.values()):
        raise ValueError('unexpected question fields')
    return subset


def inputs(d,arm,i):
    spec=read(d/'design.json')
    pilot=Path(spec['pilot'])
    mats=Path(spec['materials'])
    parts=Path(spec['index'])
    verify(parts,'inputs.sha')
    verify(pilot,'writer.sha')
    verify(Path(spec['frozen']),'inputs.sha')
    cfg=read(pilot/'design.json')
    split=read(parts/'groups.json')
    assert cfg['model']==split['model'] and sha(pilot/'writer.sha')==split['writer']
    ms=checked(mats,'seal.json',split['materials'])
    bank=checked(mats,'banks.json',ms['banks.json'])
    jobs=checked(mats,'questions.json',ms['questions.json'])
    assert len(jobs)==1549 and len(bank)==103
    keys=split['groups'][i]
    jobs=group_jobs(split['groups'],bank,jobs,i)
    base=parts/str(i)
    assert read(base/'control/queue_status.json')['state']=='complete'
    audit=read(base/'audit.json')
    done=checked(base,'done.json',audit['done'])
    assert set(keys)==audit['records'].keys()==done['streams'].keys()
    root=Path(spec['out'])
    speech=peer=None
    binding=dict(arm=arm,group=i,questions=ms['questions.json'],index=audit['done'],
                 audit=sha(base/'audit.json'),freeze=sha(d/'freeze.sha'))
    if arm=='asr':
        verify(root,'stage.sha')
        full=stage_spec(root,arm)
        path=Path(full['speech'])
        meta=checked(path,'speech-seal.json',full['speech_version'])
        speech=checked(path,'speech.json',meta['sha'])
        assert speech.keys()==bank.keys()
        ref=root/'visual'
        peer=checked(ref,'done.json',read(ref/'score-seal.json')['done.json'])
        binding.update(speech=full['speech_version'],visual=sha(ref/'score-seal.json'))
    return cfg,base,bank,done['streams'],keys,jobs,binding,speech,peer


def completed(folder,expected=None):
    path=folder/'seal.json'
    if not path.exists():
        return None
    digest=sha(path)
    if expected is not None and digest!=expected:
        raise ValueError('case digest changed')
    names=check_seal(folder,'seal.json')
    if 'result.json' not in names or names!={p.name for p in folder.glob('*.json')}-{'seal.json'}:
        raise ValueError('incomplete case seal')
    return digest


def bind(group,name,data):
    path=group/name
    if path.exists():
        if read(path)!=data:
            raise ValueError('inputs changed')
    else:
        save(path,data)


def run(d,arm,i):
    cfg,base,bank,streams,keys,jobs,binding,speech,peer=inputs(d,arm,i)
    out=d/arm/str(i)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'done.json').exists():
            raise FileExistsError('already complete')
        bind(out,'binding.json',binding)
        bind(out,'jobs.json',jobs)
        seals={}
        attempts=sorted(out.glob('attempt-*'))
        for old in attempts:
            for r in (old/'receipts').glob('*.json'):
                assert r.stem in jobs
                seals[r.stem]=completed(out/r.stem,read(r)['digest'])
                assert seals[r.stem]
        attempt=out/f'attempt-{len(attempts):04}'
        (attempt/'receipts').mkdir(parents=True)
        for uid in jobs:
            folder=out/uid
            if uid not in seals and folder.exists():
                digest=completed(folder)
                if digest:
                    seals[uid]=digest
                    save(attempt/'receipts'/(uid+'.json'),dict(digest=digest,recovered=True))
                else:
                    folder.rename(attempt/('interrupted-'+uid))
        reuse={}
        visual=Path(read(d/'design.json')['out'])/'visual'
        for uid,q in jobs.items():
            if speech is not None and speech[q['key']]['state']=='no audio track':
                digest=peer['seals'][uid]
                assert completed(visual/uid,digest)==digest
                if uid not in seals:
                    shutil.copytree(visual/uid,out/uid)
                    seals[uid]=completed(out/uid,digest)
                    save(attempt/'receipts'/(uid+'.json'),dict(digest=digest,reused=True))
                assert seals[uid]==digest
                reuse[uid]=digest
        def work(status):
            tick=time.monotonic()
            encode=embedder(cfg['encoder'])
            proc,model=load_model(cfg)
            for key in keys:
                pending=[u for u,q in jobs.items() if q['key']==key and u not in seals]
                if not pending:
                    continue
                hashes=checked(base/key,'seal.json',streams[key]['seal'])
                idx=checked(base/key,'index.json',hashes['index.json'])
                tape=Path(bank[key]['tape'])
                assert sha(tape)==bank[key]['tape_sha']
                _,times,refs=replay_packets(tape)
                lookup=dict(zip(times,refs,strict=True))
                search=Search(idx,encode,speech=speech[key] if speech is not None else None,video=key)
                for uid in pending:
                    folder=out/uid
                    folder.mkdir()
                    execute(folder,jobs[uid]['question'],search,times,completion(proc,model,folder,lookup),True)
                    digest=completed(folder)
                    assert digest
                    seals[uid]=digest
                    save(attempt/'receipts'/(uid+'.json'),dict(digest=digest))
                    status('reading',video=key,uid=uid,completed=len(seals),planned=len(jobs))
            save(attempt/'cost.json',dict(seconds=time.monotonic()-tick))
        if seals.keys()!=jobs.keys():
            leased(attempt,'01',cfg['lease_mib'],work)
        assert seals.keys()==jobs.keys()
        save(out/'done.json',dict(binding=binding,seals=seals,reused=reuse,attempts=len(attempts)+1,
            seconds=sum(read(f)['seconds'] for f in out.glob('attempt-*/cost.json')),
            observed_case_seconds=sum(read(out/u/'result.json')['elapsed'] for u in jobs if u not in reuse)))


def merge(d,arm):
    root=Path(read(d/'design.json')['out'])
    verify(root,'stage.sha')
    spec=stage_spec(root,arm)
    sources=inventory(spec)
    jobs=questions(spec,sources)
    index=read(root/'index/done.json')
    seals,reused,paths,parts={},{},{},[]
    for i in range(6):
        cfg,_,_,streams,keys,sub,binding,_,_=inputs(d,arm,i)
        assert all(cfg[k]==spec[k] for k in ('model','encoder','lease_mib'))
        assert all(streams[k]==index['streams'][k] for k in keys)
        folder=d/arm/str(i)
        result=read(folder/'done.json')
        assert result['binding']==binding==read(folder/'binding.json')
        assert sub==read(folder/'jobs.json') and sub.keys()==result['seals'].keys()
        if sub.keys() & seals.keys():
            raise ValueError('duplicated questions')
        for u,q in sub.items():
            assert q==jobs[u] and completed(folder/u,result['seals'][u])
            paths[u]=(folder/u).resolve(strict=True)
        seals.update(result['seals'])
        reused.update(result['reused'])
        parts.append(dict(group=i,digest=sha(folder/'done.json'),seconds=result['seconds'],
                          attempts=result['attempts'],observed_case_seconds=result['observed_case_seconds']))
    assert seals.keys()==jobs.keys() and len(jobs)==1549
    target=root/arm
    target.mkdir()
    for u,path in paths.items():
        (target/u).symlink_to(path,target_is_directory=True)
    save(target/'jobs.json',jobs)
    save(target/'done.json',dict(seals=seals,reused=reused,index=sha(root/'index/done.json'),parts=parts,
         speech_version=spec['speech_version'] if arm=='asr' else None,seconds=sum(p['seconds'] for p in parts)))
    (target/'control').mkdir()
    save(target/'control/queue_status.json',dict(state='complete',mode='assembled',completed=len(seals),
         source=str(d),at=time.strftime('%F %T')))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('arm',choices=['visual','asr'])
    parser.add_argument('group',choices=[str(i) for i in range(6)]+['merge'])
    parser.add_argument('--gpu',choices=['01'],required=True)
    args=parser.parse_args()
    if args.group=='merge':
        merge(args.root,args.arm)
    else:
        run(args.root,args.arm,int(args.group))
