"""Stratified offline sampling. Keep labels separate from OCR and group assignments."""
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
import re
import sys
from PIL import Image, ImageDraw, ImageFont
from sample_stream_words import read,save,sha
from replay_stream_words import main as replay
import hashlib


def pool(root,key):
    d=root/key
    receipts=read(d/'seal.json')['receipts']
    for b in read(d/'blocks.json'):
        j=b['periodic']
        path=d/'raw'/f'{j:05}.json'
        assert sha(path)==receipts[str(j)]
        meta=read(path)
        tsv=path.with_suffix('.tsv')
        assert meta['hashes'][tsv.name]==sha(tsv)
        lines=defaultdict(list)
        for n,line in enumerate(tsv.read_text().splitlines()[1:],2):
            v=line.split('\t')
            if len(v)==12 and v[0]=='5' and re.fullmatch('[a-zA-Z0-9]{3,}',v[-1]) and not v[-1].isdigit():
                lines[tuple(v[1:5])].append((n,v))
        for group in lines.values():
            support=[n for n,v in group if float(v[-2])>=85]
            for n,v in group:
                if not 0<=float(v[-2])<70 or len(v[-1])<4:
                    continue
                digest=hashlib.sha256(f'{key},{j},{n}'.encode()).hexdigest()
                yield digest,dict(key=key,index=j,line=n,source=str(path),box=list(map(int,v[6:10])),
                                  word=v[-1],conf=float(v[-2]),receipt=receipts[str(j)],support=support)


def select(items):
    quota={True:9,False:9}
    frames=set()
    words=set()
    for digest,r in sorted(items):
        group=bool(r['support'])
        w=r['word'].lower()
        if not quota[group] or r['index'] in frames or w in words:
            continue
        quota[group]-=1
        frames.add(r['index'])
        words.add(w)
        yield hashlib.sha256(('blind'+digest).encode()).hexdigest(),r


def prepare(root,key,d):
    items=list(pool(root,key))
    rows=sorted(select(items))
    d.mkdir()
    save(d/'pool.json',items)
    if not rows:
        save(d/'manifest.json',[])
        save(d/'blind.json',dict(labels={},ambiguous=[],no_visible_word=[]))
        return
    (d/'crops').mkdir()
    sheet=Image.new('RGB',(1080,96*((len(rows)+2)//3)),'#eeeeee')
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    for i,(_,row) in enumerate(rows):
        path=Path(row['source']).with_suffix('.png')
        assert sha(path)==read(Path(row['source']))['hashes'][path.name]
        x,y,w,h=row['box']
        with Image.open(path) as im:
            rect=(max(0,x-4),max(0,y-3),min(im.width,x+w+4),min(im.height,y+h+3))
            crop=im.crop(rect)
        crop=crop.resize((crop.width*3,crop.height*3),Image.Resampling.LANCZOS)
        file=d/'crops'/f'{i:02}.png'
        crop.save(file)
        row.update(rect=rect,crop=sha(file),id=i)
        crop.thumbnail((320,90))
        x,y=i%3*360,i//3*96
        draw.text((x+2,y+35),str(i),fill='black',font=font)
        sheet.paste(crop,(x+30,y+48-crop.height//2))
    sheet.save(d/'blind.png')
    save(d/'manifest.json',[r for _,r in rows])


def report(d,keys):
    results={}
    deltas=[]
    for key in keys:
        sub=d/key
        if not (sub/'report.json').exists():
            replay(sub)
        rows=read(sub/'traces.json')
        labels=read(sub/'blind.json')
        out=results[key]={}
        for group in (True,False):
            selected=[r for r in rows if bool(r['support'])==group]
            valid=[r for r in selected if r['label']]
            out[group]=dict(n=len(selected),readable=len(valid),
                            blank=sum(r['id'] in labels['no_visible_word'] for r in selected),
                            gain=sum(r['original']!=r['label']==r['always'] for r in valid),
                            loss=sum(r['original']==r['label']!=r['always'] for r in valid),
                            unverified=sum(not r['label'] and r['always']!=r['original'] for r in selected))
        if min(v['n'] for v in out.values())>=5:
            deltas.append(Fraction(out[True]['readable'],out[True]['n'])-Fraction(out[False]['readable'],out[False]['n']))
    complete=len(deltas)==4
    p=None
    if complete:
        null=[sum(z*s for z,s in zip(deltas,signs)) for signs in product((-1,1),repeat=4)]
        p=sum(abs(z)>=abs(sum(deltas)) for z in null)/len(null)
    save(d/'report.json',dict(results=results,complete=complete,p=p,passed=complete and min(deltas)>0))


if __name__=='__main__':
    d=Path(sys.argv[1])
    root=Path(read(d/'design.json')['source'])
    keys=read(root/'sample.json')['chosen'][2:]
    if sys.argv[2]=='report':
        report(d,keys)
    else:
        key=sys.argv[2]
        assert key in keys
        prepare(root,key,d/key)
