import unittest
from phase_targets import required


class PhaseTargets(unittest.TestCase):
    def test_budget(self):
        rows = [(120, 40, 60, 10)] * 3
        self.assertEqual(required(rows, 70, 2), 2)
        self.assertIsNone(required(rows, 50, 2))
        self.assertEqual(required(rows, 90, 2), 1)
        self.assertEqual(required(rows, 30, float('inf')), 4)
