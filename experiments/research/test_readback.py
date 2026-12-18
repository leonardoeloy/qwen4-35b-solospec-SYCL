import unittest
from readback import ROW,summarize
class ReadbackTest(unittest.TestCase):
    def test_reuse_and_duplicates(self):
        trace=[f'G 0x10 {2*ROW} 0','R 0x10 0 1','R 0x10 0 2',
               f'G 0x10 {2*ROW} 3','R 0x10 0 4',f'R {16+ROW:x} 0 5']
        self.assertEqual(summarize(trace),dict(blocks=2,rows=4,used=3,unused_MiB=.95))
    def test_orphan_or_partial(self):
        for trace in [['R 0x10 0 0'],['G 0x10 31 0'],[f'G 0x10 {ROW} 0','R 0x11 0 1']]:
            with self.assertRaises(AssertionError):
                summarize(trace)
