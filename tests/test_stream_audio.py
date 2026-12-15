from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import unittest

from script.stream_audio import windows
from script.report_stream_audio import route, channel


def source(tail, gap=0):
    streams=SimpleNamespace(audio=[SimpleNamespace(rate=44100)],
                            video=[SimpleNamespace(start_time=0,duration=31,time_base=Fraction(1))])
    def frames(audio):
        x=np.r_[np.zeros(30*44100),np.full(44100,tail)].astype(np.float32)
        for i in range(0,len(x),1024):
            block=x[None,i:i+1024]
            yield SimpleNamespace(pts=i+(gap if i else 0),sample_rate=44100,time_base=Fraction(1,44100),
                                  format=SimpleNamespace(name='fltp'),samples=block.shape[1],
                                  to_ndarray=lambda:block)
    return SimpleNamespace(streams=streams,decode=frames)


CLOCK={'video':{'pts':[0],'duration':31}}


class AudioTests(unittest.TestCase):
    def test_window_causal_and_partial(self):
        a,b=[list(windows(source(t),CLOCK)) for t in (0,1)]
        assert len(a)==len(b)==2 and a[0][1]==a[1][0]==30*44100
        assert [len(x) for _,_,x in a]==[480000,16000]
        assert np.array_equal(a[0][2],b[0][2])
        assert not np.array_equal(a[1][2],b[1][2])


    def test_broken_clock(self):
        with self.assertRaises(AssertionError):
            list(windows(source(0,1),CLOCK))


    def test_shift_budget_and_ties(self):
        docs=[set() for _ in range(8)]
        rows=[dict(frames=list(range(i*4,i*4+4))) for i in range(8)]
        speech=docs[:-1]+[{'bell'}]
        arms=route('bell bell',docs,speech,rows)['arms']
        assert arms['aligned']['selected']==[7,0,1,2]
        assert arms['shifted']['selected']==[3,0,1,2]
        assert arms['visual']['selected']==[0,1,2,3]
        assert all(len(set(v['frames']))==16 for v in arms.values())
        assert channel('bell',[{'bell'}]*8)['scores']==[0]*8
