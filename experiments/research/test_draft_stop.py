from unittest import TestCase
from draft_stop import estimate, simulate, features


class LearnedStop(TestCase):
    def test_history(self):
        rows=[[(20,.6),(23,.25)],[(1030,.5),(30,.2)],[(4,1.)]]
        self.assertEqual(features(rows,2)[2],.3)
        self.assertEqual(features(rows,2),features(rows[:2],2))
        w=[[0]*11]*2
        self.assertEqual(estimate(w,rows,2),.5)
        data=[(0,a,rows) for a in (0,1,2,3)]
        self.assertEqual(simulate(w,data,.5)['saved'],0)
        self.assertEqual(simulate(w,data,.51),dict(stops=[0,4],lost=1,saved=4))
