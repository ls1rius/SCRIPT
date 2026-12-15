"""Separable vision and query encoding on frozen retained pixels."""
import sys,os,time
from pathlib import Path
import torch
from transformers import CLIPTokenizer,CLIPModel,CLIPImageProcessor
import numpy as np
from PIL import Image
from write_stream_ocr import read,save,sha


def run(d):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(4)
    cfg=read(d/'design.json')
    src=Path(cfg['source'])/'7b/frames'
    clip=Path(cfg['clip'])
    weights=sha(clip/'model.safetensors')
    assert weights==read(Path('workdirs/online-lv-altcue-20261214-r1/seal.json'))['model']
    tic=time.monotonic()
    proc=CLIPImageProcessor.from_pretrained(clip,local_files_only=True)
    tok=CLIPTokenizer.from_pretrained(clip,local_files_only=True)
    net=CLIPModel.from_pretrained(clip,local_files_only=True).eval()
    load=time.monotonic()-tic
    plan=read(d/'plan.json')
    dest=d/'encoded'
    dest.mkdir(exist_ok=True)
    sealed={}
    for key,r in plan.items():
        path=src/(key+'.npy')
        assert sha(path)==r['sha']
        out=dest/(key+'.json')
        bank=dest/(key+'.npz')
        if out.exists():
            old=read(out)
            assert old['source']==r['sha'] and old['bank']==sha(bank) and old['model']==weights
        else:
            tic=time.monotonic()
            pixels=np.load(path)
            images=[Image.fromarray(x).resize((224,224),Image.Resampling.BICUBIC) for x in pixels]
            x=proc(images=images,return_tensors='pt',do_resize=False,do_center_crop=False).pixel_values
            with torch.inference_mode():
                h=net.vision_model(pixel_values=x).pooler_output
                vis=torch.nn.functional.normalize(net.visual_projection(h)).numpy()
            timage=time.monotonic()-tic
            tic=time.monotonic()
            texts=[r['stem'],'a scene from a video']
            req=tok(texts,return_tensors='pt',padding=True,truncation=True,max_length=77)
            with torch.inference_mode():
                h=net.text_model(**req).pooler_output
                txt=torch.nn.functional.normalize(net.text_projection(h)).numpy()
            score=txt.astype(float)@vis.astype(float).T
            tquery=time.monotonic()-tic
            assert score.shape==(2,4) and np.isfinite(score).all()
            payload=dict(vis=vis,txt=txt,pixels=x.numpy(),ids=req.input_ids.numpy(),mask=req.attention_mask.numpy())
            if bank.exists():
                with np.load(bank) as z:
                    assert all(np.array_equal(z[k],v) for k,v in payload.items())
            else:
                with bank.open('xb') as f:np.savez(f,**payload)
            save(out,dict(texts=texts,source=r['sha'],model=weights,image_seconds=timage,
                          query_seconds=tquery,bank=sha(bank),scores=score.tolist()))
        sealed[key]=sha(out)
        if len(sealed)%20==0:print(len(sealed),flush=True)
    save(d/'seal.json',dict(files=sealed,load=load,model=weights))


if __name__=='__main__':run(Path(sys.argv[1]))
