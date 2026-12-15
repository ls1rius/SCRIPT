import unittest

from script.audit_hierarchy_routes import audit


class RouteAudit(unittest.TestCase):
    def setUp(self):
        self.memory = dict(clips=[dict(times=list(range(16)), entities=[]),
                                  dict(times=[16], entities=['dog'])],
                           scenes=[dict(span=[0, 2])])
        self.routes = {'q': dict(F=dict(times=list(range(16))), H=dict(times=list(range(1, 17))))}

    def test_actual_views(self):
        result = audit(self.memory, self.routes)
        self.assertEqual(result['differences']['q'], dict(added=[16], removed=[0], new_clips=[1]))
        self.assertEqual(result['clips_with_mentions'], 1)
        self.routes['q']['H'] = self.routes['q']['F']
        self.assertEqual(audit(self.memory, self.routes)['changed'], 0)

    def test_invalid(self):
        for t in [17, 15]:
            self.routes['q']['H']['times'][-1] = t
            with self.assertRaises(ValueError):
                audit(self.memory, self.routes)
        self.memory['scenes'][0]['span'] = [0, 1]
        with self.assertRaisesRegex(ValueError, 'partition'):
            audit(self.memory, self.routes)
