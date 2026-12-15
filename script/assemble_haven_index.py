"""Consolidate disjoint audited index parts without repeating any generation."""
from pathlib import Path
import argparse

from script.audit_haven_probe import check_seal
from script.run_haven_stage import checked,read,save,sha,verify,inventory


def collect(parts,sources,model):
    verify(parts,'inputs.sha')
    split=read(parts/'groups.json')
    if split['model']!=model:
        raise ValueError('model changed')
    entries={}
    receipts=[]
    seconds=0
    locations={}
    for i,group in enumerate(split['groups']):
        base=parts/str(i)
        assert read(base/'control/queue_status.json')['state']=='complete'
        audit=read(base/'audit.json')
        done=checked(base,'done.json',audit['done'])
        frozen=read(base/'inputs.json')
        assert done['streams'].keys()==audit['records'].keys()==frozen.keys()==set(group)
        if len(set(group))!=len(group) or entries.keys() & set(group):
            raise ValueError('duplicate index key')
        for k in group:
            entry=done['streams'][k]
            if entry['memory']!=sources[k][1] or entry['memory']!=frozen[k]:
                raise ValueError('memory drift '+k)
            assert sha(base/k/'seal.json')==entry['seal']
            check_seal(base/k,'seal.json')
            assert audit['records'][k]['calls']==entry['calls']
            entries[k]=entry
            locations[k]=(base/k).resolve(strict=True)
        receipts.append(dict(group=i,done=audit['done'],audit=sha(base/'audit.json')))
        seconds+=done['seconds']
    assert entries.keys()==sources.keys()
    return dict(streams=entries,seconds=seconds,parts=receipts,manifest=sha(parts/'inputs.sha')),locations


def assemble(root,parts):
    verify(root,'stage.sha')
    spec=read(root/'design.json')
    assert spec['scope']=='full'
    sources=inventory(spec)
    result,locations=collect(parts,sources,spec['model'])
    target=root/'index'
    target.mkdir()
    for key,path in locations.items():
        (target/key).symlink_to(path,target_is_directory=True)
    save(target/'done.json',result)
    save(target/'assembled.json',dict(source=str(parts),done=sha(target/'done.json'),n=len(locations)))


def attach(root,speech):
    verify(root,'stage.sha')
    spec=read(root/'design.json')
    assert spec['scope']=='full' and spec['speech_version'] is None
    sources=inventory(spec)
    version=read(speech/'speech-seal.json')
    assert version['videos'].keys()==sources.keys()
    streams=checked(speech,'speech.json',version['sha'])
    assert streams.keys()==sources.keys()
    for k,r in streams.items():
        assert r['key']==k and r['state']==version['videos'][k]['state']
        assert len(r['chunks'])==version['videos'][k]['chunks']
    for name,digest in read(root/'visual/score-seal.json').items():
        assert sha(root/'visual'/name)==digest
    save(root/'speech-input.json',dict(design=sha(root/'design.json'),visual=sha(root/'visual/score-seal.json'),
         speech=str(speech),speech_version=sha(speech/'speech-seal.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('parts',type=Path)
    parser.add_argument('--attach-speech',action='store_true')
    args=parser.parse_args()
    (attach if args.attach_speech else assemble)(args.root,args.parts)
