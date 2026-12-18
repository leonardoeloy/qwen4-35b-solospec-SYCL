from unittest import TestCase
from width_probe import intervals

class Widths(TestCase):
    def test_clips_and_failures(self):
        rows=[[0,n,1000000*i,1000000*i+500,0] for i,n in enumerate((48,4,4,4,4,2))]
        self.assertEqual(intervals(rows,4),[1.,1.])
        self.assertEqual(intervals(rows,8),[])
        rows[3][-1]=1
        with self.assertRaises(ValueError):intervals(rows,4)
