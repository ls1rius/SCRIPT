"""Question-only prompt sampling, one draw per video."""
import hashlib,json,sys
from pathlib import Path
def draw(d):
    c=json.loads((d/'design.json').read_text())
    raw=Path(c['source']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==c['sha']
    items=json.loads(raw)
    def rank(kind,x):
        return hashlib.sha256(f"20261214:{kind}:{x}".encode()).hexdigest()
    rows=[]
    for key in sorted({v['key'] for v in items.values()},key=lambda x:rank('video',x))[:32]:
        u=min((u for u,v in items.items() if v['key']==key),key=lambda x:rank('q',x))
        rows.append(dict(uid=u,key=key))
        print(len(rows),items[u]['text'][0])
    with (d/'ids.json').open('x') as f:json.dump(rows,f,indent=2)
if __name__=='__main__':draw(Path(sys.argv[1]))
