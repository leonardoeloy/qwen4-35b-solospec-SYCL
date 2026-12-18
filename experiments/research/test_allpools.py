import unittest
from search import check_remote,floor
from drift import compare
from q4bench import P

class ShortPools(unittest.TestCase):
    def test_eligibility(self):
        a={'allpools':'test'}
        target='q4_allpools active draft=0 pools=32 limit=32\n'
        draft='q4_allpools active draft=1 pools=1 limit=32\n'
        for bad in (draft,target,target+draft.replace('pools=1','pools=33'),target+draft.replace('pools=1','pools=0')):
            with self.assertRaises(RuntimeError):check_remote(a,{},bad)
        result={}
        check_remote(a,result,target+draft)
        self.assertEqual(len(result['allpools_checks']),2)

    def test_matched_control(self):
        d=P/'trials/146a51f03963'
        if not (d/'repeat.jsonl').exists():self.skipTest('missing historical run')
        self.assertEqual(compare(P/'base.jsonl',d)['exact'],20)
        r=dict(config={'drift_source':d.name},context=131072,ffn_layers=40,score={'parity':True},
               repeat={'parity':True,'floor':5},agent={'ok':True,'floor':5})
        self.assertEqual(floor(r),0)
