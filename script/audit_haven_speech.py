"""Verify ASR records from the two frozen local runs. No QA data is used."""
import json
import sys
from pathlib import Path
from script.run_qwen_memory import read,save,sha


def track(folder, key, meta, hashes, tokenizer):
    total = meta['samples']
    if abs(total/16000-meta['source']['clocks']['audio']['duration']) >= 0.15:
        raise ValueError('duration mismatch')
    if meta['source']['audio_minus_video']!=0 or meta['source']['group']!=key:
        raise ValueError('unaligned source')
    rows = []
    for i,start in enumerate(range(0,total,15*16000)):
        file = folder/key/f'{i}.json'
        digest = hashes[f'{key}/{i}.json']
        if sha(file)!=digest:
            raise ValueError(f'bad chunk {file}')
        c = read(file)
        end = min(total,start+15*16000)/16000
        if (c['start']!=start/16000 or c['end']!=end or not c['ids']
                or tokenizer.decode(c['ids'],skip_special_tokens=True)!=c['text']):
            raise ValueError(f'bad transcript {file}')
        rows.append(dict(start=c['start'],end=end,text=c['text'],speaker=None,
                         source=str(file),sha=digest))
    expected = {f'{key}/{i}.json' for i in range(len(rows))}
    actual = {str(p.relative_to(folder)) for p in (folder/key).glob('*.json')}
    if not rows or expected!=actual or expected!={p for p in hashes if p.startswith(key+'/')}:
        raise ValueError('missing or extra chunk')
    return dict(key=key,state='transcribed',member=meta['member'],pcm=meta['pcm'],chunks=rows)


def audit(d):
    from transformers import WhisperTokenizerFast
    cfg = read(d/'design.json')
    assert sha(d/'model/model.safetensors')==cfg['weight_sha']
    tok = WhisperTokenizerFast.from_pretrained(d/'model',local_files_only=True)
    src = {v['group']:v for v in map(json.loads,Path(cfg['source']).read_text().splitlines()) if v['dataset']=='LVBench'}
    streams = {}
    for folder,keys in ((Path(cfg['reuse']),cfg['prior']),(d,cfg['keys'])):
        assert read(folder/'control/queue_status.json')['state']=='complete'
        assert read(folder/'design.json')['weight_sha']==cfg['weight_sha']
        meta = read(folder/'audio.json')
        hashes = read(folder/'done.json')['hashes']
        assert set(meta)==set(keys)=={p.split('/')[0] for p in hashes}
        for k in keys:
            assert k not in streams and src[k]==meta[k]['source']
            streams[k] = track(folder,k,meta[k],hashes,tok)
    for k in cfg['silent']:
        assert k not in streams and 'audio' not in src[k]['clocks'] and not src[k]['audio']
        streams[k]=dict(key=k,state='no audio track',chunks=[])
    assert set(streams)==set(read(Path(cfg['run'])/'banks.json'))
    stats = {k:dict(state=v['state'],chunks=len(v['chunks']),
                    empty=sum(not x['text'].strip() for x in v['chunks'])) for k,v in streams.items()}
    save(d/'speech.json',streams)
    save(d/'speech-seal.json',dict(sha=sha(d/'speech.json'),videos=stats,
                                  transcribed=sum(r['state']=='transcribed' for r in streams.values()),
                                  chunks=sum(r['chunks'] for r in stats.values())))
    print(read(d/'speech-seal.json'))


if __name__=='__main__':
    audit(Path(sys.argv[1]))
