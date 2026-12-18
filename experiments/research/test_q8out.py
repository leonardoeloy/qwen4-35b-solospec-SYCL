import unittest
from search import check_remote

def trace(widths):
    return ''.join(f"q4_output verified blk.{i}.{'attn_output' if i%4==3 else 'ssm_out'}.weight rows=2048 width={n}\n"
                   for n in widths for i in range(40))

class OutputSplit(unittest.TestCase):
    def test_validation(self):
        rows=trace((4,8,12))
        result={}
        check_remote({'q8out':'digest'},result,rows)
        self.assertEqual(result['output_checks'],{4:40,8:40,12:40})
        for bad in [trace((4,8)),rows+trace((12,)),rows.replace('blk.0.','blk.1.'),
                    rows.replace('blk.3.attn_output','blk.3.ssm_out'),rows+trace((9,))]:
            with self.assertRaises(RuntimeError):
                check_remote({'q8out':'digest'},{},bad)
    def test_capacity(self):
        cfg=dict(q8out='digest',full_context=True)
        check_remote(cfg,{},trace((4,)))
        for bad in ['',trace((4,)).split('\n',1)[1]]:
            with self.assertRaises(RuntimeError):
                check_remote(cfg,{},bad)
