import unittest
from draft_calibration import blocks,train,validation
from fit_rerank import samples,score,features

class Rerank(unittest.TestCase):
    def test_alignment(self):
        lines=['12 8 1 4:0.6 3:0.4','12 8 2 1:0.55 2:0.45','12 8 3 9:1 0:0','14 2 1 3:1 0:0']
        ids=[8,4,2,3]
        rows=list(blocks(lines,ids))
        data=[dict(rounds=rows,ids=ids)]
        self.assertEqual([y for x,y in samples(data)],[1,-1])
        self.assertEqual(score(data,[-1]+[0]*18)['changes'],2)
        with self.assertRaises(ValueError):list(blocks(lines,[8,1,2,3]))
        with self.assertRaises(ValueError):list(blocks(lines[:1]+lines[2:],ids))
    def test_disjoint(self):
        self.assertEqual(len(set(train+validation)),24)
    def test_features(self):
        x=features([22,11,22],[(11,.51),(42,.49)],1,{11:.1})
        self.assertEqual(len(x),19)
        self.assertEqual(x[-1],.1)
        self.assertEqual(x[-5],1)
