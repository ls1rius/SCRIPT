"""Question-dependent visual retrieval on immutable clip observations."""
import math


def visual_ranking(clips, scores):
    seen=set()
    ranking=[]
    for i,clip in enumerate(clips):
        times=clip['times']
        if (not times or times!=sorted(set(times)) or seen.intersection(times)
                or any(not math.isfinite(scores[t]) for t in times)):
            raise ValueError('invalid visual candidates')
        seen.update(times)
        t=min(times,key=lambda x:(-scores[x],x))
        ranking.append(dict(clip=i,score=float(scores[t]),time=t))
    return sorted(ranking,key=lambda x:(-x['score'],x['time']))


def initial_visual(index, question, ranks):
    """Same five-record presentation as text search, only the initial route differs."""
    clips = {r['span'][0]:(k,r) for k,r in index['records'].items() if r['kind']=='clip'}
    if len(ranks)!=len(clips) or {r['clip'] for r in ranks}!=set(clips):
        raise ValueError('invalid visual ranking coverage')
    if (any(not math.isfinite(r['score']) for r in ranks)
            or ranks!=sorted(ranks,key=lambda x:(-x['score'],x['time']))):
        raise ValueError('invalid ordering')
    ranking,selected=[],[]
    for row in ranks:
        k,record=clips[row['clip']]
        if not record['first']<=row['time']<=record['last']:
            raise ValueError('anchor outside clip')
        ranking.append([k,row['score']])
        if len(selected)<5:
            selected.append(dict(id=k,score=row['score'],first=record['first'],
                                 last=record['last'],text=record['text']))
    return dict(query=question,levels=['clip'],ranking=ranking,selected=selected)


class VisualFirst:
    def __init__(self,search,initial):
        self.search=search
        self.initial=initial
        self.overview=search.overview
        self.speech=getattr(search,'speech',None)

    def find(self,query,levels,limit):
        if levels==['clip','scene','entity']:
            if limit!=5 or query!=self.initial['query']:
                raise ValueError('unexpected initial request')
            return self.initial
        return self.search.find(query,levels,limit)

    def dialogue(self,*args):
        return self.search.dialogue(*args)
