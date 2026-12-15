"""Reconstruct the CPU tool probe from actual model outputs and local frames. No gold."""
import hashlib
from pathlib import Path
import sys

from script.probe_haven_query import read, sha, replay_packets, matched_frame
from script_core.haven_tools import build_index
from script_core.haven_query import run_query, sample


def check_seal(root, name):
    seal = read(root/name)
    for p, digest in seal.items():
        if sha(root/p) != digest:
            raise ValueError(p)
    return set(seal)


class ArchivedSearch:
    """Validate selected records against all logged scores, without embedding inference."""
    def __init__(self, index, rankings, speech=None):
        self.records = index['records']
        self.overview = self.records[index['root']]
        self.rankings = iter(rankings)
        self.speech = speech['chunks'] if speech and speech['state']=='transcribed' else None

    def dialogue(self, query, limit=3):
        call = next(self.rankings)
        assert call['query']==query
        scores = call['ranking']
        assert sorted(i for i,s in scores)==[i for i,r in enumerate(self.speech) if r['text'].strip()]
        assert all(-1.0001 <= s <= 1.0001 for i,s in scores)
        assert scores==sorted(scores,key=lambda r:-r[1])
        assert call['selected']==[dict(chunk=i,score=s,start=self.speech[i]['start'],
                                       end=self.speech[i]['end'],text=self.speech[i]['text'],
                                       speaker=None) for i,s in scores[:limit]]
        return call

    def find(self, query, levels, limit):
        call = next(self.rankings)
        assert call['levels']==levels and call['query']==query
        scores = call['ranking']
        expected = [k for k,r in self.records.items() if r['kind'] in levels]
        assert sorted(k for k,s in scores)==sorted(expected)
        assert all(-1.0001 <= s <= 1.0001 for k,s in scores)
        assert scores==sorted(scores,key=lambda r:-r[1])
        seen, selected = set(), []
        for k,s in scores:
            r = self.records[k]
            span = tuple(r['span'])
            if span in seen:
                continue
            seen.add(span)
            row = dict(id=k,score=s,first=r['first'],last=r['last'],text=r['text'])
            if r['kind']=='entity':
                row.update(mention=r['mention'],context=self.records[r['sources'][0]]['text'])
            selected.append(row)
            if len(selected)==limit:
                break
        assert call['selected']==selected
        return call


def audit(d):
    import torch
    from transformers import AutoProcessor
    torch.set_num_threads(3)
    spec = read(d/'design.json')
    root = Path(spec['run'])
    cfg = read(root/'design.json')
    check_seal(d,'index-seal.json')
    proc = AutoProcessor.from_pretrained(cfg['model'],local_files_only=True)
    key = spec['key']
    tape = Path(cfg['baseline'])/'7b/banks'/('stream_'+key)
    assert sha(tape)==read(root/'banks.json')[key]['tape_sha']
    _, times, refs = replay_packets(tape)
    lookup = dict(zip(times,refs,strict=True))
    memory = read(Path(spec['memory']))
    assert sha(Path(spec['memory']))==read(d/'source.json')['source']
    assert all(t in lookup for c in memory['clips'] for t in c['times'])
    summaries = []
    def summary(prompt):
        stem = f'summary-{len(summaries)}'
        x,y = [read(d/f'{stem}.{s}.json') for s in ('input','output')]
        text = proc.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True)
        assert x['text']==text and x['ids']==proc(text=[text],return_tensors='pt').input_ids.tolist()
        assert proc.tokenizer.decode(y['ids'],skip_special_tokens=True)==y['raw']
        summaries.append(y['seconds'])
        return y['raw']
    index = build_index(memory,summary)
    assert read(d/'index.json')==index
    uid,q = next((u,r) for u,r in read(Path(cfg['cohort'])/'cohort.json').items() if r['key']==key)
    result,calls = replay_case(d/uid,q['question'],index,times,lookup,proc,diagnostic=True)
    return dict(uid=uid,summary_calls=len(summaries),summary_seconds=sum(summaries),result=result,calls=calls)


def replay_case(folder, question, index, times, lookup, proc, *, tools=True, diagnostic=False, speech=None, adapt=False, visual_initial=None, typed=False):
    expected = check_seal(folder,'seal.json')
    consumed = {'result.json'}
    def fetch(name):
        consumed.add(name)
        return read(folder/name)
    ranks = [fetch('initial.trace.json')]
    if speech and speech['state']=='transcribed':
        ranks.append(fetch('transcript.trace.json'))
    for f in sorted(folder.glob('step-*.trace.json')):
        row = read(f)
        if 'search' in row:
            ranks.append(row['search'])
    archive = ArchivedSearch(index,ranks if visual_initial is None else ranks[1:],speech)
    search = archive
    if visual_initial is not None:
        from script_core.haven_visual import VisualFirst
        assert ranks[0]==visual_initial
        search = VisualFirst(archive,visual_initial)
    def log(tag,row):
        assert row==fetch(tag+'.trace.json')
    calls = {}
    def replay(tag,prompt,frames,limit):
        x = fetch(tag+'.input.json')
        y = fetch(tag+'.output.json')
        images = [matched_frame(lookup[t]) for t in frames]
        assert x['frames']==[[t,*lookup[t][1:],hashlib.sha256(im.tobytes()).hexdigest()]
                              for t,im in zip(frames,images)]
        content = [dict(type='image') for _ in frames]+[dict(type='text',text=prompt)]
        text = proc.apply_chat_template([dict(role='user',content=content)],tokenize=False,add_generation_prompt=True)
        assert text==x['text'] and x['limit']==limit
        enc = proc(text=[text],images=images or None,return_tensors='pt')
        assert x['ids']==enc.input_ids.tolist() and x['tokens']==enc.input_ids.shape[1]
        if limit:
            assert len(y['ids'])<=limit and y['value']==proc.tokenizer.decode(y['ids'],skip_special_tokens=True)
        else:
            assert y['ids']==[proc.tokenizer.encode(a,add_special_tokens=False) for a in 'ABCD']
        calls[tag]=dict(seconds=y['seconds'],tokens=x['tokens'],frames=len(frames))
        return y['value']
    result = run_query(question,search,times,replay,log,tools=tools,adapt=adapt,typed=typed)
    assert next(archive.rankings,None) is None
    assert all(read(folder/'result.json')[k]==v for k,v in result.items())
    if diagnostic and not any(c['frames'] for c in calls.values()):
        replay('diagnostic-vision','Describe visible text and people, preserving uncertainty.',sample(times,0,4,True),96)
    assert expected==consumed=={p.name for p in folder.glob('*.json') if p.name!='seal.json'}
    return result,calls



if __name__=='__main__':
    import json
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
