from unittest import TestCase
from carry_report import report
from carry_probe import mismatch

class CarryTest(TestCase):
    def test_cross(self):
        def info(i,flag):
            return dict(flags=flag,prior=i,opening=3,draft=0 if flag&2 else i,early=[3],target=[7,8],first=None)
        rows=[dict(rep=r,test=j,code=info(0,2+j//4),prose=info(j//4,j%4)) for r in range(2) for j in range(8)]
        x=report(rows)
        self.assertEqual(x['carry']['draft'],4)
        self.assertEqual(x['reset']['draft'],0)
        self.assertEqual(x['replay_changes']['code'],0)
        with self.assertRaises(ValueError):report(rows[:-1])
        with self.assertRaises(ValueError):report(rows+rows[:1])
        rows[0]['prose']['flags']=1
        with self.assertRaises(ValueError):report(rows)
    def test_prefix(self):
        self.assertEqual(mismatch([1,2],[1,3,5]),1)
        self.assertIsNone(mismatch([1,2],[1,2,5]))
