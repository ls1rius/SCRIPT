"""Export question stems, adjacent links and pointers only."""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script.run_twin_linked_qa import reader,read


def prepare(d):
    root=Path(read(d/'design.json')['source'])
    directory=root/'7b'
    reader.clean.verify(directory)
    cases=read(directory/'cases.json')
    peaks=read(root/'sealed.json')['results']
    plan={}
    for key,c in cases.items():
        links=[c['arms'][name] for name in ('A','B')]
        ordinals=c['ordinals']
        assert sorted(links[0]+links[1])==list(range(4))
        for (i,j),t in zip(links,peaks[key]['peaks'][:2],strict=True):
            assert ordinals[i]==t and ordinals[j]==t+1
        assert c['times']==[t/4 for t in ordinals]
        for arm,(a,b) in dict(X=(0,1),Y=(1,0)).items():
            assert c['arms'][arm]==sorted([links[a][0],links[b][1]])
        path=directory/'frames'/(key+'.npy')
        plan[key]=dict(links=links,ordinals=ordinals,stem=c['question'],
                       sha=hashlib.sha256(path.read_bytes()).hexdigest())
    assert len(plan)==284
    with (d/'plan.json').open('x') as f:
        json.dump(plan,f,indent=2)


if __name__=='__main__':
    prepare(Path(sys.argv[1]))
