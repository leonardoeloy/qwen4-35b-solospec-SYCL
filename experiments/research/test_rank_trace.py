import unittest
from rank_trace import analyze

class RankTrace(unittest.TestCase):
    rows=['20 1 1 2:.8 3:.2','20 1 2 4:.6 5:.4','22 5 1 6:1','24 7 1 9:1','25 8 1 2:1']
    def test_hits(self):
        r=analyze(self.rows,[1,2,5,6,7,8])
        self.assertEqual((r['rounds'],r['full'],r['emitted']),(3,1,5))
        self.assertEqual(r['rank'],{2:1,0:1})
        self.assertEqual(r['single_leaf_credit'][2],2)
    def test_corrupt(self):
        for ids in ([1,3,5,6,7,8],[1,2,4,6,7,8]):
            with self.assertRaises(ValueError):analyze(self.rows,ids)
        with self.assertRaises(ValueError):analyze(self.rows[1:],[1,2,5,6,7,8])
