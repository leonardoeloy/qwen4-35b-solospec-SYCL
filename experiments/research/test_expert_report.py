import unittest
from expert_report import summarize

class ExpertReport(unittest.TestCase):
    def test_clocks(self):
        block=[f'50 4 {i} 100000 2000' for i in range(40)]
        row=summarize(block*4)[50][4]
        self.assertEqual(row['primary_ms'],4)
        self.assertEqual(row['barrier_ms'],.08)
        self.assertEqual(row['by_layer_us'],[2.]*40)
        for bad in [block[:-1],block[1:],block[:3]+['50 8 3 1000 1']+block[4:],
                    ['50 4 0 -1 2']+block[1:]]:
            with self.assertRaises(ValueError):summarize(bad)

    def test_quota(self):
        from search import check_remote
        cfg=dict(layout_mode=2,quota=52)
        text=''.join(f'q4_ffn layer={i} peer=80 ranked=52\n' for i in range(40))
        check_remote(cfg,{},text)
        for t in [text.replace('ranked=52','ranked=50'),text.replace('layer=1 ','layer=2 ')]:
            with self.assertRaises(RuntimeError):check_remote(cfg,{},t)
