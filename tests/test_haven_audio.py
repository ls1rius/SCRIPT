import unittest
from script.extend_haven_speech import bounds, RATE


class Audio(unittest.TestCase):
    def setUp(self):
        self.record=dict(state='decoded',samples=RATE*10,duration_error=0,
                         audio_minus_video=0,streams=[dict(codec_type='video',duration='10'),
                                                       dict(codec_type='audio')])

    def test_offsets(self):
        self.assertEqual(bounds(self.record),(0,10*RATE,0))
        self.assertEqual(bounds(dict(self.record,audio_minus_video=1)),(0,9*RATE,RATE))
        self.assertEqual(bounds(dict(self.record,audio_minus_video=-1)),(RATE,10*RATE,-RATE))
        self.assertEqual(bounds(dict(self.record,samples=10*RATE+320)),(0,10*RATE+320,0))

    def test_missing(self):
        self.assertIsNone(bounds(dict(state='no audio track',streams=[dict(codec_type='video')])))
        for change in (dict(state='no audio track'),dict(duration_error=0.2),dict(audio_minus_video=11)):
            with self.assertRaises(ValueError):
                bounds(dict(self.record,**change))
