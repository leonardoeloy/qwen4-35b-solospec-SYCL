from unittest import TestCase
from fit_extension import features,expectation,evaluate

class TestExtension(TestCase):
    def test_prefix(self):
        prefix=[[(3,.85),(6,.14)]]*3
        self.assertEqual(features(prefix),features(prefix+[[(-1,4)]]*4))
        self.assertEqual(len(features(prefix)),17)
        with self.assertRaises(ValueError):features(prefix[:2])
        with self.assertRaises(ValueError):features(prefix[:2]+[[(3,.15),(6,.24)]])
    def test_extra_cost(self):
        self.assertEqual(expectation([1],[[0]]*4),2)
        r=evaluate([([1],1),([1],7)],[[0]]*4,1.5)
        self.assertEqual(r['fixed']['extra'],4)
        self.assertEqual(r['fixed']['relative_rate'],round(10/9,5))
        self.assertEqual(r['oracle']['relative_rate'],round(10/7.5,5))
        self.assertEqual(r['policies']['2']['relative_rate'],1)
