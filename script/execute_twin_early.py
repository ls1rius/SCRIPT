"""Replay closed 24 Hz intervals only when retained image support is insufficient."""
import sys
import time
from pathlib import Path
from fractions import Fraction
import json
import av
import cv2
import numpy as np
from PIL import Image
from seek_twin_context import features, raster, relation, read, save, sha


def clip(path, left, right, visible):
    if not 0 <= left < right <= visible or right-left != Fraction(1,4):
        raise ValueError("invalid or unavailable interval")
    clocks, frames = [], []
    with av.open(str(path)) as container:
        video = container.streams.video[0]
        video.thread_count = 1
        if video.start_time != 0:
            raise ValueError("expected zero origin")
        container.seek(int(left/video.time_base), stream=video, backward=True, any_frame=False)
        for frame in container.decode(video=0):
            t = frame.pts * frame.time_base
            if t > right:
                raise ValueError("missing right endpoint")
            clocks.append([frame.pts, str(frame.time_base), float(t)])
            if t < left:
                continue
            if t != left + Fraction(len(frames),24):
                raise ValueError("unexpected frame clock")
            frames.append(raster(frame))
            if t == right:
                break
    if len(frames) != 7:
        raise ValueError("incomplete clip")
    return clocks, np.stack(frames)


def inspect_pair(images, net, path, left, right):
    tic = time.monotonic()
    a, b = [np.asarray(Image.fromarray(im).resize((56,32), Image.Resampling.BOX)
                       .convert('L'), dtype=int) for im in images]
    diff = float(abs(a-b).mean())
    initial = 'B' if diff >= 35 else 'same'
    rec = dict(d=diff, first=initial, final=initial, action='keep',
               gate_s=time.monotonic()-tic, match_s=0, replay_s=0, decode_s=0)
    if not 20 <= diff <= 50:
        return rec, None
    tic = time.monotonic()
    links = relation(*(features(im,net) for im in images))
    rec.update(links=links, match_s=time.monotonic()-tic)
    if links['support']:
        return dict(rec, action='local', final='same'), None
    tic = time.monotonic()
    pts, seq = clip(path, left, right, right)
    decoded = time.monotonic()
    for im, f in zip(images, (seq[0],seq[-1])):
        if not np.array_equal(im,cv2.cvtColor(f,cv2.COLOR_YUV2RGB_I420)):
            raise ValueError("source mismatch")
    steps = np.abs(np.diff(seq[:,:196].astype(int),axis=0)).mean(axis=(1,2)).tolist()
    c = max(steps)/sum(steps) if sum(steps) else 0.
    return dict(rec, action='read', pts=pts, steps=steps, concentration=c,
                final='B' if c>=.6 else 'same', decode_s=decoded-tic,
                replay_s=time.monotonic()-tic), seq


def run(d, root, s):
    sources = {r['group']+'_'+Path(r['path']).stem:r for r in
               map(json.loads,Path(read(root/'design.json')['sources']).read_text().splitlines())}
    plan = read(root/'plan.json')
    net = cv2.SIFT_create(nfeatures=512)
    result = []
    for i, row in enumerate(read(root/'review/rows.json')):
        key = row['key']
        src = sources[key]
        left,right = [Fraction(plan[key]['ordinals'][j],4) for j in row['indices']]
        paths = [root/'review'/f'{i}-{j}.png' for j in range(2)]
        tic = time.monotonic()
        images = [np.asarray(Image.open(p).convert('RGB')) for p in paths]
        elapsed = time.monotonic()-tic
        rec, seq = inspect_pair(images,net,src['path'],left,right)
        rec.update(id=i,key=key,source=src,interval=[float(left),float(right)],
                   input_s=elapsed,images=[sha(p) for p in paths])
        if seq is not None:
            file = d/f'{s}-{i}.npy'
            with file.open('xb') as f:
                np.save(f,seq)
            rec.update(sha=sha(file))
        result.append(rec)
    save(d/f'run{s}.json',result)


def verify(d, root, s, ref):
    result = read(d/f'run{s}.json')
    expected = read(ref/f'route{s}.json')
    gate = read(root/'gate.json')
    pred = read(root/'pred.json')
    assert len(result)==len(expected)==len(pred)==60
    for i, r in enumerate(result):
        assert r['d']==gate[str(i)]['d'] and r['key']==pred[i]['key']
        assert r['action']==expected[i]['action']
        assert r['final']==expected[i]['final']==pred[i]['pred']['adaptive']
        if r['action']=='read':
            assert sha(Path(r['source']['path']))==r['source']['sha']
            assert sha(d/f'{s}-{i}.npy')==r['sha']==sha(root/f'{i}.npy')
            assert r['pts']==read(root/'seek'/f'{i}.json')['pts']
    return dict(reads=sum(r['action']=='read' for r in result),
                frames=sum(len(r.get('pts',[])) for r in result),
                **{k:sum(r[k] for r in result) for k in
                   ('input_s','gate_s','match_s','decode_s','replay_s')})


if __name__=='__main__':
    cv2.setNumThreads(1)
    dest = Path(sys.argv[1])
    cfg = read(dest/'design.json')
    roots = list(map(Path,cfg['source']))
    if sys.argv[2]=='run':
        for s,root in enumerate(roots):
            run(dest,root,s)
    elif sys.argv[2]=='verify':
        report = [verify(dest,root,s,Path(cfg['reference'])) for s,root in enumerate(roots)]
        assert sum(r['reads'] for r in report)==6
        save(dest/'report.json',report)
        print(report)
