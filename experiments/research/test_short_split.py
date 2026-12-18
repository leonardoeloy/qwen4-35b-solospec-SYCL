import unittest
from search import check_remote

class Short(unittest.TestCase):
    def test_coverage(self):
        log=lambda n:'\n'.join(f'q4_extra verified blk.{i}.attn_q.weight rows=8192 width={n}' for i in range(40))
        cfg=dict(short_split=True)
        r={}
        with self.assertRaises(RuntimeError):check_remote(cfg,r,log(2))
        with self.assertRaises(RuntimeError):check_remote(cfg,r,log(2)+'\n'+log(3).replace('blk.2.','blk.1.'))
        check_remote(cfg,r,log(2)+'\n'+log(3))
        self.assertEqual(r['short_checks'],{2:40,3:40})
        check_remote(dict(cfg,full_context=True),{},'')

    def test_refine(self):
        import search
        def result(value):
            return dict(context=131072,ffn_layers=40,score=dict(parity=True),
                        repeat=dict(parity=True,floor=value),agent=dict(ok=True,floor=value))
        def tag(cut):
            return search.key(dict(short_split=True,early=cut,q8split='test'))
        seen={tag(.55):result(1.5)}
        choose=lambda:search.short_cutoffs({},'test',seen)
        self.assertEqual(choose(),(.55,.75))
        seen[tag(.75)]=result(1.4)
        self.assertEqual(choose()[-1],.45)
        seen[tag(.75)]=result(1.6)
        self.assertEqual(choose()[-1],.65)
        seen[tag(.75)]['agent']['ok']=False
        self.assertEqual(choose(),(.55,.75))
