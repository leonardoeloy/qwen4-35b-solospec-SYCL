from unittest import TestCase
from select_extension import choose,estimate

class SelectTest(TestCase):
    def test_select(self):
        curve={1:dict(min=.9,median=1.5),2:dict(min=.995,median=1.15),3:dict(min=1,median=1.1)}
        self.assertEqual(choose(curve),2)
        with self.assertRaises(ValueError):choose({1:curve[1]})
    def test_replay(self):
        self.assertEqual(estimate(1.5,[(2,2),(1,7)],2),1)
        self.assertAlmostEqual(estimate(1.5,[(2,2),(3,7)],2),11/7/1.25)
        with self.assertRaises(ValueError):estimate(1.5,[],2)
