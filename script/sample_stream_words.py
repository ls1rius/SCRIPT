"""Create blind audit sheets from sealed periodic observations."""
import hashlib
import json
import re
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from write_stream_ocr import read, save, sha


def sample(root,key):
    d=root/key
    receipts=read(d/'seal.json')['receipts']
    pool=[]
    for b in read(d/'blocks.json'):
        j=b['periodic']
        path=d/'raw'/f'{j:05}.json'
        assert sha(path)==receipts[str(j)]
        meta=read(path)
        tsv=path.with_suffix('.tsv')
        assert meta['hashes'][tsv.name]==sha(tsv)
        for n,line in enumerate(tsv.read_text().splitlines()[1:],2):
            v=line.split('\t')
            if len(v)!=12 or v[0]!='5' or not re.fullmatch('[a-zA-Z0-9]{4,}',v[-1]) or v[-1].isdigit():
                continue
            conf=float(v[-2])
            if not (0<=conf<70 or 90<=conf<=100):
                continue
            digest=hashlib.sha256(f'{key},{j},{n}'.encode()).hexdigest()
            pool.append((digest,dict(key=key,index=j,line=n,source=str(path),box=list(map(int,v[6:10])),
                                     word=v[-1],conf=conf,receipt=receipts[str(j)])))
    available={True:12,False:12}
    frames=set()
    words=set()
    for digest,item in sorted(pool):
        w=item['word'].lower()
        low=item['conf']<70
        if w in words or item['index'] in frames or not available[low]:
            continue
        frames.add(item['index'])
        words.add(w)
        available[low]-=1
        yield hashlib.sha256(('blind'+digest).encode()).hexdigest(),item


def main(d):
    root=Path(read(d/'design.json')['source'])
    keys=read(root/'sample.json')['chosen'][:2]
    rows=sorted(pair for key in keys for pair in sample(root,key))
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


if __name__=='__main__':
    main(Path(sys.argv[1]))
