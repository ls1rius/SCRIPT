"""Frozen offline HAVEN-style indexing and read-only QA for one or more sealed writers."""
import argparse
from pathlib import Path
import time
import shutil

from script.probe_haven_query import completion
from script.run_haven_paired import checked, execute
from script.run_qwen_comparison import embedder, read_memory, replay_packets
from script.run_qwen_memory import read, save, sha, verify, leased, load_model
from script_core.haven_query import Search
from script_core.haven_tools import build_index


def inventory(spec):
    materials = Path(spec['materials'])
    expected = checked(materials,'banks.json',spec['banks_sha'])
    sources = {}
    for writer in spec['writers']:
        root = Path(writer['path'])
        verify(root,'writer.sha')
        assert sha(root/'writer.sha')==writer['version']
        assert read(root/'control/queue_status.json')['state']=='complete'
        cfg = read(root/'design.json')
        assert not cfg['smoke'] and cfg['model']==spec['model']
        streams = checked(root,'seal.json',writer['seal'])['streams']
        banks = read(root/'banks.json')
        assert streams.keys()==banks.keys()
        for k, digest in streams.items():
            if k in sources:
                raise ValueError('duplicate writer source')
            b = expected[k]
            if b['20']!=banks[k]['20'] or b['tape_sha']!=banks[k]['tape_sha']:
                raise ValueError('sampling or tape mismatch')
            sources[k]=(root,digest,b)
    if spec['scope']=='full':
        assert sources.keys()==expected.keys() and len(sources)==103
    elif spec['scope']=='pilot':
        assert len(sources)==20
    else:
        raise ValueError('unknown split')
    return sources


def questions(spec, keys):
    all_q = checked(Path(spec['materials']),'questions.json',spec['questions_sha'])
    if spec['scope']=='pilot':
        q = checked(Path(spec['cohort']),'cohort.json',spec['cohort_sha'])
        assert len(q)==276
        jobs = {u:all_q[u] for u in q}
        assert all(jobs[u]==dict(key=r['key'],question=r['question']) for u,r in q.items())
    else:
        assert spec['scope']=='full' and len(all_q)==1549
        jobs = all_q
    assert {r['key'] for r in jobs.values()}==set(keys)
    assert all(set(r)=={'key','question'} for r in jobs.values())
    return jobs


def synthesize(folder, memory, call):
    counter = []
    def generate(prompt):
        tag = f'summary-{len(counter)}'
        counter.append(tag)
        return call(tag,prompt,[],160)
    index = build_index(memory,generate)
    save(folder/'index.json',index)
    save(folder/'seal.json',{f.name:sha(f) for f in folder.glob('*.json')})
    return len(counter)


def index_all(out, spec, sources, status):
    start = time.monotonic()
    proc,model = load_model(spec)
    seals = {}
    for k,(root,digest,bank) in sources.items():
        folder = out/k
        folder.mkdir()
        memory = read_memory(root,k,digest,bank)
        tick = time.monotonic()
        calls = synthesize(folder,memory,completion(proc,model,folder,{}))
        seals[k]=dict(seal=sha(folder/'seal.json'),memory=digest,calls=calls,
                      seconds=time.monotonic()-tick,bytes=sum(p.stat().st_size for p in folder.glob('*.json')))
        status('indexed',video=k,completed=len(seals),planned=len(sources))
    save(out/'done.json',dict(streams=seals,seconds=time.monotonic()-start))


def stage_spec(root,arm):
    spec=read(root/'design.json')
    if arm=='asr' and not spec.get('speech_version'):
        assert spec['scope']=='full'
        extra=read(root/'speech-input.json')
        assert extra['design']==sha(root/'design.json')
        assert extra['visual']==sha(root/'visual/score-seal.json')
        spec.update(speech=extra['speech'],speech_version=extra['speech_version'])
    return spec


def closed_index(root):
    if (root/'assembled.json').exists():
        receipt=read(root/'assembled.json')
        done=checked(root,'done.json',receipt['done'])
        assert receipt['n']==len(done['streams'])==103 and done['parts']
    else:
        assert read(root/'control/queue_status.json')['state']=='complete'


def answer_all(out,spec,sources,index_root,arm,status):
    start = time.monotonic()
    closed_index(index_root)
    index_seal = read(index_root/'done.json')['streams']
    assert index_seal.keys()==sources.keys()
    jobs = questions(spec,sources)
    speech = None
    if arm=='asr':
        path = Path(spec['speech'])
        seal = checked(path,'speech-seal.json',spec['speech_version'])
        speech = checked(path,'speech.json',seal['sha'])
        assert set(speech)==set(sources)
    elif arm not in ('text','visual'):
        raise ValueError('unknown configuration')
    reuse={}
    if arm=='asr' and any(s['state']=='no audio track' for s in speech.values()):
        peer=out.parent/'visual'
        previous=checked(peer,'done.json',read(peer/'score-seal.json')['done.json'])
        assert previous['index']==sha(index_root/'done.json') and read(peer/'jobs.json')==jobs
    save(out/'jobs.json',jobs)
    encode = embedder(spec['encoder'])
    proc,model = load_model(spec)
    seals = {}
    for k,(_,digest,bank) in sources.items():
        assert index_seal[k]['memory']==digest
        folder = index_root/k
        hashes = checked(folder,'seal.json',index_seal[k]['seal'])
        idx = checked(folder,'index.json',hashes['index.json'])
        tape = Path(bank['tape'])
        assert sha(tape)==bank['tape_sha']
        _,times,refs = replay_packets(tape)
        lookup = dict(zip(times,refs,strict=True))
        search = Search(idx,encode,speech=speech[k] if speech is not None else None,video=k)
        for uid,q in jobs.items():
            if q['key']!=k:
                continue
            dest = out/uid
            if arm=='asr' and speech[k]['state']=='no audio track':
                assert search.speech is None
                files=checked(peer/uid,'seal.json',previous['seals'][uid])
                assert all(sha(peer/uid/name)==digest for name,digest in files.items())
                shutil.copytree(peer/uid,dest)
                reuse[uid]=previous['seals'][uid]
            else:
                dest.mkdir()
                execute(dest,q['question'],search,times,completion(proc,model,dest,lookup),arm!='text')
            seals[uid]=sha(dest/'seal.json')
            status('reading',video=k,uid=uid,completed=len(seals),planned=len(jobs))
    assert seals.keys()==jobs.keys()
    save(out/'done.json',dict(seals=seals,reused=reuse,speech_version=spec.get('speech_version') if arm=='asr' else None,index=sha(index_root/'done.json'),seconds=time.monotonic()-start))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('stage',choices=['index','text','visual','asr'])
    parser.add_argument('--gpu',choices=['01'],required=True)
    args=parser.parse_args()
    verify(args.root,'stage.sha')
    spec=stage_spec(args.root,args.stage)
    sources=inventory(spec)
    out=args.root/args.stage
    if args.stage!='index':
        questions(spec,sources)
        closed_index(args.root/'index')
    if args.stage=='asr':
        assert read(args.root/'visual/control/queue_status.json')['state']=='complete'
        assert spec['speech_version']
    out.mkdir()
    def job(status):
        if args.stage=='index':
            index_all(out,spec,sources,status)
        else:
            answer_all(out,spec,sources,args.root/'index',args.stage,status)
    leased(out,args.gpu,spec['lease_mib'],job)


if __name__=='__main__':
    main()
