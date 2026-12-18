from unittest import TestCase
from stage_sample import summarize


class StageSample(TestCase):
    def test_rotation(self):
        lines=[' '.join(map(str,[turn,layer]+[k*1000 for k in range(6 if layer%4==3 else 8)]))
               for turn in range(40) for layer in range(turn%10,40,10)]
        report=summarize(lines)
        self.assertEqual(report['stage_ms']['attention'],.01)
        self.assertEqual(report['stage_ms']['linear_input'],.03)
        self.assertEqual(report['stage_ms']['routing'],.04)
        for bad in (lines[:-1],lines[1:]+[lines[1]],lines+['41 1 1 2'],lines[::-1][1:]):
            with self.assertRaises(ValueError):summarize(bad)
