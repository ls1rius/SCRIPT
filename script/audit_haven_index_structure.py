"""Verify the searchable content of each sealed index without exposing questions."""
import sys
from pathlib import Path
from collections import Counter

from script.run_haven_paired import checked,read,save,sha


def structure(index,tokenize):
    nodes=index['records']
    root=nodes[index['root']]
    assert root['kind']=='global'
    clips=[k for k,n in nodes.items() if n['kind']=='clip']
    n=len(clips)
    assert n>0 and root['span']==[0,n]
    for i,k in enumerate(clips):
        c=nodes[k]
        assert c['span']==[i,i+1] and c['sources']==[i] and c['first']<=c['last']
        if i:
            assert nodes[clips[i-1]]['last']<c['first']
    seen=set()
    def visit(k):
        if k in seen:
            raise ValueError('repeated child or cycle')
        seen.add(k)
        node=nodes[k]
        lo,hi=node['span']
        assert 0<=lo<hi<=n
        assert node['first']==nodes[clips[lo]]['first'] and node['last']==nodes[clips[hi-1]]['last']
        if node['kind']=='clip':
            return
        assert node['kind'] in ('global','section','scene')
        pos=lo
        for ref in node['sources']:
            child=nodes[ref]
            assert child['span'][0]==pos
            pos=child['span'][1]
            visit(ref)
        assert pos==hi
    visit(index['root'])
    tags=set()
    mentions=[]
    redundant=0
    singleton=0
    for k,node in nodes.items():
        if node['kind']=='entity':
            i,j=map(int,node['mention'].split('/'))
            assert 0<=i<n and j>=0 and (i,j) not in tags
            assert node['sources']==[clips[i]]
            assert all(node[f]==nodes[clips[i]][f] for f in ('span','first','last'))
            tags.add((i,j))
            seen.add(k)
            mentions.append(node['text'])
        if node['kind']=='scene':
            lo,hi=node['span']
            if hi==lo+1:
                singleton+=1
                redundant+=int(node['text']==nodes[clips[lo]]['text'])
    assert seen==set(nodes)
    docs=[x['text'] for x in nodes.values() if x['kind'] in ('clip','entity','scene')]
    lengths=tokenize(docs)
    assert len(lengths)==len(docs)
    return dict(clips=n,scenes=sum(r['kind']=='scene' for r in nodes.values()),
        singletons=singleton,duplicate_scenes=redundant,mentions=len(tags),
        mentioned_clips=len({i for i,j in tags}),distinct_mention_strings=len(set(mentions)),
        searchable=len(docs),empty=sum(not x.strip() for x in docs),
        overlong=sum(v>512 for v in lengths),max_tokens=max(lengths))


def run(d,i):
    from transformers import AutoTokenizer
    parts=Path(read(d/'design.json')['index'])
    writer=Path(read(parts/'design.json')['pilot'])
    tok=AutoTokenizer.from_pretrained(read(writer/'design.json')['encoder'],local_files_only=True)
    def tokenize(texts):
        return [len(ids) for ids in tok(texts, truncation=False)['input_ids']]
    root=parts/str(i)
    audit=read(root/'audit.json')
    done=checked(root,'done.json',audit['done'])
    assert set(read(parts/'groups.json')['groups'][i])==audit['records'].keys()==done['streams'].keys()
    rows={}
    for k,s in done['streams'].items():
        seal=checked(root/k,'seal.json',s['seal'])
        index=checked(root/k,'index.json',seal['index.json'])
        row=structure(index,tokenize)
        assert row['mentions']==audit['records'][k]['entity'] and row['clips']==audit['records'][k]['clip']
        rows[k]=dict(row,bytes=s['bytes'],calls=s['calls'])
    total=Counter()
    for r in rows.values():
        total.update(r)
    total['max_tokens']=max(r['max_tokens'] for r in rows.values())
    save(d/f'group-{i}.json',dict(done=audit['done'],audit=sha(root/'audit.json'),records=rows,
              totals=total,seconds=done['seconds'],passes=not (total['empty'] or total['overlong'])))
    print(i,dict(total),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),int(sys.argv[2]))
