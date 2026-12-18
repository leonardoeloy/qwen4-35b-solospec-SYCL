from clock_report import analyze
import unittest

class ProcessClock(unittest.TestCase):
    def test_host_intervals(self):
        rows=[]
        ns=0
        for i in range(10):
            for ctx,n,ms in [(1,4,12),(0,4,1)]+[(0,1,2)]*3:
                rows.append((ctx,n,ns,ns+100000,0))
                ns+=ms*1000000
        report=analyze(rows)
        self.assertEqual(report['rounds'],9)
        self.assertEqual(report['by_width'],{4:dict(rounds=9,median_ms=dict(target=12,state=1,draft=6,round=19))})
        self.assertEqual(report['mean_ms'],dict(target=12,state=1,draft=6,round=19,
                            target_inside=.1,state_inside=.1,draft_inside=.3))
        rows[0]=(1,4,0,13000000,0)
        with self.assertRaises(ValueError):analyze(rows)
