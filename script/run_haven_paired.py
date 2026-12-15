"""Paired read-only retrieval/tool tasks sharing one index, encoder and Qwen reader."""
import sys
import time
from pathlib import Path

from script.probe_haven_query import completion, read, save, sha, embedder, replay_packets
from script_core.haven_query import Search, run_query


def checked(d, name, expected):
    if sha(d/name) != expected:
        raise ValueError(f'changed {d/name}')
    return read(d/name)


def paired_inputs(d):
    spec = read(d/'design.json')
    root = Path(spec['index'])
    src = read(root/'design.json')
    cfg = read(Path(src['run'])/'design.json')
    idx = checked(root,'index.json',read(root/'index-seal.json')['index.json'])
    key = src['key']
    mats = Path(spec['materials'])
    seal = read(mats/'seal.json')
    bank = checked(mats,'banks.json',seal['banks.json'])[key]
    tape = Path(bank['tape'])
    if sha(tape)!=bank['tape_sha']:
        raise ValueError('tape mismatch')
    questions = checked(mats,'questions.json',seal['questions.json'])
    cohort = Path(cfg['cohort'])
    subset = checked(cohort,'cohort.json',read(cohort/'cohort_seal.json')['cohort'])
    jobs = {u:r['question'] for u,r in subset.items() if r['key']==key and u!=spec['excluded']}
    assert len(jobs)==22 and spec['excluded'] in subset and subset[spec['excluded']]['key']==key
    assert all(questions[u]==dict(key=key,question=q) for u,q in jobs.items())
    return cfg,idx,tape,jobs


def execute(folder, question, search, times, call, tools, *, adapt=False, typed=False):
    def log(tag,data):
        save(folder/(tag+'.trace.json'),data)
    start = time.monotonic()
    result = run_query(question,search,times,call,log,tools=tools,adapt=adapt,typed=typed)
    result['elapsed'] = time.monotonic()-start
    save(folder/'result.json',result)
    save(folder/'seal.json',{p.name:sha(p) for p in folder.glob('*.json')})
    return result


def paired(d):
    from script.run_haven_cpu import local_model
    start = time.monotonic()
    cfg,index,tape,jobs = paired_inputs(d)
    save(d/'jobs.json',jobs)
    _,times,refs = replay_packets(tape)
    lookup = dict(zip(times,refs,strict=True))
    search = Search(index,embedder(cfg['encoder']))
    proc,model = local_model(cfg)
    save(d/'ready.json',dict(seconds=time.monotonic()-start))
    seals = {}
    for tools in (False,True):
        arm = d/('tools' if tools else 'text')
        arm.mkdir()
        for uid, question in jobs.items():
            folder = arm/uid
            folder.mkdir()
            print(time.strftime('%F %T'),arm.name,uid,flush=True)
            infer = completion(proc,model,folder,lookup)
            def call(tag,prompt,frames,limit):
                if tools and tag=='final':
                    peer = d/'text'/uid
                    initial = read(folder/'initial.trace.json')
                    if initial!=read(peer/'initial.trace.json'):
                        raise ValueError('initial results changed')
                    if read(folder/'stop.trace.json')['actions']==0:
                        # No tool evidence. Require byte-equivalent model input before reuse.
                        x = read(peer/'final.input.json')
                        content = [dict(type='text',text=prompt)]
                        text = proc.apply_chat_template([dict(role='user',content=content)],
                                                         tokenize=False,add_generation_prompt=True)
                        if frames or limit or x['text']!=text:
                            raise ValueError('mismatched final prompt')
                        y = read(peer/'final.output.json')
                        save(folder/'final.input.json',x)
                        save(folder/'final.output.json',dict(y,reused='text'))
                        return y['value']
                return infer(tag,prompt,frames,limit)
            execute(folder,question,search,times,call,tools)
            seals[f'{arm.name}/{uid}'] = sha(folder/'seal.json')
    save(d/'done.json',dict(seals=seals,seconds=time.monotonic()-start))


if __name__=='__main__':
    paired(Path(sys.argv[1]))
