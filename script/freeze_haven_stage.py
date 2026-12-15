"""Freeze a disjoint extension of the existing writer, or a shared-index tool evaluation."""
import argparse
from pathlib import Path
import shutil
from script.run_haven_stage import checked, inventory, questions, read, save, sha, verify
from script_core.qwen_hierarchy import segment_times


def snapshot(d, manifest, runtime=None):
    if runtime is None:
        for name in ('script','script_core'):
            shutil.copytree(name,d/'runtime'/name,ignore=shutil.ignore_patterns('__pycache__'))
    else:
        shutil.copytree(runtime,d/'runtime',ignore=shutil.ignore_patterns('__pycache__'))
    paths = sorted(d.glob('*.json'))+sorted((d/'runtime').rglob('*.py'))
    with (d/manifest).open('x') as f:
        for path in paths:
            print(sha(path),path.relative_to(d),file=f)
    verify(d,manifest)


def remaining(mats, pilot):
    seal=read(mats/'seal.json')
    banks=checked(mats,'banks.json',seal['banks.json'])
    verify(pilot,'writer.sha')
    old=read(pilot/'banks.json')
    assert len(banks)==103 and len(old)==20 and old.keys()<=banks.keys()
    for k,b in old.items():
        assert all(banks[k][field]==b[field] for field in ('20','tape_sha'))
    return {k:b for k,b in banks.items() if k not in old}


def extend(out,mats,pilot):
    banks=remaining(mats,pilot)
    cfg=read(pilot/'design.json')
    assert not cfg['smoke']
    assert read(pilot/'control/queue_status.json')['state']=='complete'
    cfg.update(scope='Same frozen visual writer on the remaining 83 LVBench sources. No questions.',
               clips=sum(len(segment_times(b['20'])) for b in banks.values()),
               baseline=str(out/'input'),parent=str(pilot))
    out.mkdir()
    tapes=out/'input/7b/banks'
    tapes.mkdir(parents=True)
    for key,b in banks.items():
        path=Path(b['tape'])
        assert sha(path)==b['tape_sha']
        (tapes/('stream_'+key)).symlink_to(path.resolve(strict=True))
    save(out/'design.json',cfg)
    save(out/'banks.json',banks)
    snapshot(out,'writer.sha',pilot/'runtime')


def freeze(out,mats,pilot,extension,speech):
    seal=read(mats/'seal.json')
    cfg=read(pilot/'design.json')
    cohort=Path(cfg['cohort'])
    roots=[pilot]+([extension] if extension else [])
    history=Path('workdirs/stream-haven-comparison-20261215-r1')
    split=Path(read(cohort/'design.json')['source'])/'partition.json'
    assert sha(split)==read(cohort/'cohort_seal.json')['partition']
    assert read(pilot/'qa/control/queue_status.json')['state']=='complete'
    spec=dict(scope='full' if extension else 'pilot',model=cfg['model'],encoder=cfg['encoder'],
              split=str(split),split_sha=sha(split),controls=str(pilot/'cases.json'),
              controls_sha=sha(pilot/'cases.json'),controls_report=sha(pilot/'report.json'),
              history=str(history),history_sha=sha(history/'rows.json'),
              lease_mib=cfg['lease_mib'],materials=str(mats),banks_sha=seal['banks.json'],
              questions_sha=seal['questions.json'],cohort=str(cohort),
              cohort_sha=read(cohort/'cohort_seal.json')['cohort'],
              writers=[dict(path=str(p),version=sha(p/'writer.sha'),seal=sha(p/'seal.json')) for p in roots],
              hypothesis='Shared grounded notes and adaptive tools improve read-only QA over the frozen M archive.',
              arms='text: initial notes only. visual: up to 10 actions, 50 frames per call. asr: add timestamped uncertain transcript with unknown speakers only after visual.',
              decision='Report all common questions, paired gains and losses, failure modes, token usage, frame counts, time and independent index size. No per-item best selection. First full target 852/1549. No writeback.',
              speech_version=None)
    sources=inventory(spec)
    questions(spec,sources)
    if speech is not None:
        version=read(speech/'speech-seal.json')
        assert set(version['videos'])==set(sources)
        assert sha(speech/'speech.json')==version['sha']
        spec.update(speech=str(speech),speech_version=sha(speech/'speech-seal.json'))
    out.mkdir()
    save(out/'design.json',spec)
    snapshot(out,'stage.sha',Path(__file__).resolve().parents[1] if Path(__file__).resolve().parents[1].name=='runtime' else None)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['extend','evaluate'])
    p.add_argument('out',type=Path)
    p.add_argument('materials',type=Path)
    p.add_argument('pilot',type=Path)
    p.add_argument('--extension',type=Path)
    p.add_argument('--speech',type=Path)
    args=p.parse_args()
    if args.mode=='extend':
        extend(args.out,args.materials,args.pilot)
    else:
        freeze(args.out,args.materials,args.pilot,args.extension,args.speech)
