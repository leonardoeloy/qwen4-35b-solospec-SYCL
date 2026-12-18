import unittest
from search import check_remote,backend_path

class PoolMask(unittest.TestCase):
    def test_validation(self):
        a=dict(poolmask=True)
        self.assertEqual(backend_path(a).parent.name,'poolmask')
        one='q4_pool verified device=0 cols=256 rows=1\n'
        two='q4_pool verified device=1 cols=256 rows=4\n'
        long='q4_pool verified device=1 cols=131072 rows=1024\n'
        with self.assertRaises(RuntimeError):check_remote(a,{},one)
        check_remote(a,{},one+two)
        a.update(full_context=True)
        with self.assertRaises(RuntimeError):check_remote(a,{},one+two)
        result={}
        check_remote(a,result,one+two+long)
        self.assertEqual(result['pool_checks'][-1],(1,131072,1024))

    def test_selective_fusion(self):
        target='q4_pool verified device=1 cols=256 rows=4\n'
        draft='q4_pool verified device=0 cols=256 rows=1\n'
        for mode,trace in [(1,target),(2,draft),(3,target+draft)]:
            cfg=dict(poolmask=True,maskdecode=mode)
            check_remote(cfg,{},trace)
            with self.assertRaises(RuntimeError):check_remote(cfg,{},trace.replace('rows=','rows=20'))
            with self.assertRaises(RuntimeError):check_remote(cfg,{},'')
            if mode!=3:
                with self.assertRaises(RuntimeError):check_remote(cfg,{},target+draft)
