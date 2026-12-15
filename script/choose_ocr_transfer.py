"""Sample finished videos from sealed vision keys, without loading prompt text."""
from pathlib import Path
import sys,os
import numpy as np
import torch
from transformers import CLIPTokenizer,CLIPTextModelWithProjection
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script.write_stream_ocr import sha,read,save


def main(d):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    cfg=read(d/'design.json')
    torch.set_num_threads(3)
    src=Path(cfg['dense'])
    clip=Path(cfg['clip'])
    assert sha(clip/'model.safetensors')==read(Path('workdirs/online-lv-altcue-20261214-r1/seal.json'))['model']
    proc=CLIPTokenizer.from_pretrained(clip,local_files_only=True)
    net=CLIPTextModelWithProjection.from_pretrained(clip,local_files_only=True).eval()
    req=proc(cfg['prompts'],return_tensors='pt',padding=True)
    with torch.inference_mode():
        txt=torch.nn.functional.normalize(net(**req).text_embeds).numpy().astype(float)
    save(d/'vectors.json',dict(ids=req.input_ids.tolist(),mask=req.attention_mask.tolist(),vec=txt.tolist()))
    base=Path('workdirs/stream-replay-access-20261214-r1')
    assert sha(base/'access.json')==read(base/'seal.json')['sha']
    used={r['key'] for r in read(base/'access.json').values()}
    results={}
    for line in Path(cfg['source']).read_text().splitlines():
        import json
        row=json.loads(line)
        key=row['group']
        if row['dataset']!='LVBench' or not (row['audio'] and row['video'] and key in used) or key in cfg['exclude']:
            continue
        path=src/'gpu/shards/s0'/f'{key}.npz'
        assert sha(path)==read(src/'verified'/f'{key}.json')['input']
        with np.load(path) as z:
            x=z['keys'].astype(float)
            sim=x@txt.T/np.linalg.norm(x,axis=1,keepdims=True)
        assert np.isfinite(sim).all() and key not in results
        results[key]=dict(n=len(x),mean=float((sim[:,0]-sim[:,1]).mean()),sha=sha(path))
    keys=sorted(results,key=lambda k:(-results[k]['mean'],k))[:6]
    assert len(keys)==6
    save(d/'sample.json',dict(chosen=keys,results=results))
    template=Path(cfg['discovery'])
    for k in keys:
        dest=d/k
        dest.mkdir()
        design=read(template/'design.json')
        design.update(key=k,scope=cfg['scope'],hypothesis=cfg['hypothesis'],retrieval=cfg['protocol']+' '+design['retrieval'].replace('all 15','all available'),criteria=cfg['criteria'])
        save(dest/'design.json',design)
        (dest/'assets').symlink_to((template/'assets').resolve(strict=True),target_is_directory=True)
    print(len(results),keys)


if __name__=='__main__':
    main(Path(sys.argv[1]))
