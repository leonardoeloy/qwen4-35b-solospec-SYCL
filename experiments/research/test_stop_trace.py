import unittest
from stop_trace import summarize

class Stop(unittest.TestCase):
    def test_boundary(self):
        rows=[dict(fixed=True,reason='stop',hash='h',cache_n=0,trace=[[0,9,7,6,3,0,0],[1,1,2,7,6,1,0]]),
              dict(fixed=False,reason='tool_calls',hash='h',cache_n=0,trace=[[0,9,7,6,3,0,0],[1,2,1,8,6,0,1],[2,5,6,7,6,0,0]])]
        report=summarize(rows)
        self.assertEqual(report['prompts'],1)
        self.assertEqual(report['same_prefix'],2)
        self.assertEqual(report['margins'],[1,-2])
        self.assertEqual(report['non_argmax'],0)
        rows[1]['trace'][0][1]=4
        self.assertEqual(summarize(rows)['same_prefix'],1)
