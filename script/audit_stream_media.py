"""Label-free local media inventory. Run once per fresh design root."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path
import av


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def probe(f):
    clocks = {}
    with av.open(f) as container:
        streams = [s[0] for s in (container.streams.video, container.streams.audio) if s]
        for s in streams:
            clocks[s.type] = dict(codec=s.codec_context.name, timebase=str(s.time_base),
                                  duration=float(s.duration*s.time_base) if s.duration else None,
                                  rate=str(s.average_rate if s.type == 'video' else s.rate),
                                  pts=[])
        for packet in container.demux(*streams):
            times = clocks[packet.stream.type]['pts']
            if len(times) < 2:
                for frame in packet.decode():
                    if frame.pts is not None and len(times) < 2:
                        times.append(float(frame.pts*frame.time_base))
            if all(len(c['pts']) == 2 for c in clocks.values()):
                break
    valid = [k for k, v in clocks.items() if len(v['pts']) == 2 and v['pts'][1] > v['pts'][0]]
    return dict(clocks=clocks, video='video' in valid, audio='audio' in valid,
                audio_minus_video=clocks['audio']['pts'][0]-clocks['video']['pts'][0]
                if len(valid) == 2 else None)


def main(d):
    cfg = json.loads((d/'design.json').read_text())
    known = json.loads(Path(cfg['seen']).read_text())['costs']
    manifest = json.loads(Path(cfg['manifest']).read_text())
    rows = []
    with (d/'sources.jsonl').open('x') as log:
        def record(opener, **row):
            try:
                with opener() as f:
                    row.update(probe(f))
            except Exception as exc:
                row['error'] = repr(exc)
            rows.append(row)
            print(json.dumps(row), file=log, flush=True)

        for path in sorted(Path(cfg['archives']).glob('*.zip.part')):
            sha = digest(path)
            assert sha == manifest[path.name.split('.')[0]]['sha256']
            with zipfile.ZipFile(path) as z:
                for item in z.infolist():
                    key = Path(item.filename).stem
                    record(lambda: z.open(item), dataset='LVBench', group=key, seen=key in known,
                           path=str(path), member=item.filename, sha=sha, bytes=item.file_size)
        for path in sorted(Path(cfg['twin']).glob('*/*.mp4')):
            record(lambda: path.open('rb'), dataset='TwinPast', group=path.parent.name,
                   path=str(path), sha=digest(path), bytes=path.stat().st_size)
    out = {}
    for name in ('LVBench', 'TwinPast'):
        part = [r for r in rows if r['dataset'] == name]
        out[name] = dict(files=len(part), groups=len({r['group'] for r in part}),
                         errors=sum('error' in r for r in part),
                         video=sum(bool(r.get('video')) for r in part),
                         av=sum(bool(r.get('video') and r.get('audio')) for r in part),
                         new_lv=[r['group'] for r in part if r.get('seen') is False])
    print(out)
    with (d/'report.json').open('x') as f:
        json.dump(out, f, indent=2)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
