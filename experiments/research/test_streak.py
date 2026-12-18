from unittest import TestCase
from unittest.mock import patch
from search import streak_bracket,key

class Streak(TestCase):
    def test_streak(self):
        base=dict(streak=6,burst=.99995,survival=.98,second=.97)
        mid=dict(base,streak=3)
        self.assertEqual(list(streak_bracket(base,{})),[mid])
        self.assertEqual(list(streak_bracket(base,{key(mid):dict(error='timeout')})),[mid])
        for score,n in ((0,5),(1.77,1)):
            with patch('search.floor',return_value=score):
                self.assertEqual(list(streak_bracket(base,{key(mid):dict(config=mid)})),
                                 [mid,dict(base,streak=n)])

    def test_boundary(self):
        base=dict(streak=6)
        for m,e,expected in ((1.79,0,[3,1,2]),(0,1.77,[3,5,4]),(1.77,1.8,[3,1]),(0,0,[3,5])):
            seen={key(dict(streak=3)):dict(speed=m),key(dict(streak=expected[1])):dict(speed=e)}
            with patch('search.floor',side_effect=lambda r:r['speed']):
                self.assertEqual([c['streak'] for c in streak_bracket(base,seen)],expected)
