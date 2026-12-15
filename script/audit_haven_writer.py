"""Verify the complete video-only writer inputs and outputs before extending or indexing."""
import argparse
from pathlib import Path

from script.run_qwen_comparison import read_memory
from script.run_qwen_memory import read, save, sha, verify
from script.run_haven_paired import checked
from script_core.qwen_hierarchy import hierarchy, observation


def verify_video(root, key, digest, bank):
    memory = read_memory(root,key,digest,bank)
    folder = root/key
    clips = memory['clips']
    calls = {}
    for clip in clips:
        name = clip['call']
        if name not in calls:
            calls[name] = read(folder/(name+'.output.json'))['texts']
        raw = calls[name][clip['row']]
        assert raw == clip['raw']
        assert all(clip[k]==v for k,v in observation(raw).items())
    assert sum(map(len,calls.values()))==len(clips)
    outputs = []
    for window in memory['windows']:
        lo,hi = window['span']
        if hi-lo==1:
            outputs.append('{"starts":[0]}')
        else:
            text, = read(folder/f'scene-{lo:04}.output.json')['texts']
            outputs.append(text)
    assert hierarchy(clips,outputs)==memory
    return dict(clips=len(clips),valid=sum(c['valid'] for c in clips),
                with_entities=sum(bool(c['entities']) for c in clips),scenes=len(memory['scenes']),
                windows=len(outputs),bytes=(folder/'sealed.json').stat().st_size)


def audit(root, mats, count):
    verify(root,'writer.sha')
    assert read(root/'control/queue_status.json')['state']=='complete'
    banks = read(root/'banks.json')
    streams = read(root/'seal.json')['streams']
    source = checked(mats,'banks.json',read(mats/'seal.json')['banks.json'])
    assert streams.keys()==banks.keys() and len(streams)==count
    result = {}
    for key,digest in streams.items():
        b = source[key]
        assert all(b[field]==banks[key][field] for field in ('20','tape_sha'))
        assert sha(Path(b['tape']))==b['tape_sha']
        result[key] = verify_video(root,key,digest,b)
    totals = {k:sum(r[k] for r in result.values()) for k in next(iter(result.values()))}
    assert totals['clips']==read(root/'design.json')['clips']
    return dict(totals=totals,videos=result,seal=sha(root/'seal.json'),version=sha(root/'writer.sha'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('materials',type=Path)
    p.add_argument('pilot',type=Path)
    p.add_argument('--extension',type=Path)
    args = p.parse_args()
    report = dict(pilot=audit(args.pilot,args.materials,20))
    if args.extension:
        report['extension']=audit(args.extension,args.materials,83)
        left,right = report.values()
        assert not left['videos'].keys() & right['videos'].keys()
        assert left['totals']['clips']+right['totals']['clips']==13906
    save(args.out,report)
