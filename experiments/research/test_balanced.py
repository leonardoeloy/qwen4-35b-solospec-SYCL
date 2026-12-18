import unittest
from placement import balanced_order

class Balanced(unittest.TestCase):
    def test_spread(self):
        original=[list(range(6))]
        groups=[[{0,1},{0,1},{2,3}]]
        self.assertEqual(balanced_order(original,groups,2),[[0,2,1,3,4,5]])
        self.assertEqual(original,[list(range(6))])

    def test_incomplete(self):
        with self.assertRaises(ValueError):balanced_order([[1,0]],[[]],1)
