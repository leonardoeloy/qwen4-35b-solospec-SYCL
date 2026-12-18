import unittest, search

class Post(unittest.TestCase):
    def test_checks(self):
        lines=[f'q4_hcpost verified {k}-{i} n=4' for i in range(40) for k in ('hc_combine','l_last')]
        for invalid in [lines[:-1],lines+[lines[0]],lines[:-1]+[lines[0]]]:
            with self.assertRaises(RuntimeError):search.check_remote(dict(hcpost=True),{},'\n'.join(invalid))
        result={}
        search.check_remote(dict(hcpost=True),result,'\n'.join(lines))
        self.assertEqual(result['post_checks'],80)
        self.assertEqual(search.backend_path(dict(hcpost=True,input_mode='pull')).parent.name,'hcpost')
    def test_index(self):
        for n in range(2,13):
            for tok in range(n):
                for stream in range(4):
                    for col in (0,1,2047):
                        j=8192*tok+stream*2048+col
                        self.assertEqual((j//8192,j//2048%4,j%2048),(tok,stream,col))
    def test_cross_requires_independent_evidence(self):
        def row(text,agent):
            return dict(context=131072,ffn_layers=40,score=dict(parity=True),
                        repeat=dict(parity=True,floor=text),agent=dict(ok=True,floor=agent))
        base=dict(input_mode='pull')
        post=dict(base,hcpost=True)
        seen={search.key(base):row(1.56,1.57),search.key(post):row(1.58,1.49)}
        pick=lambda:search.cross_vocab(base,post,seen,'sha')
        self.assertIsNone(pick())
        for n,speed in ((131072,1.55),(196608,1.52)):
            seen[search.key(dict(base,draft_vocab=n,vocab_sha='sha'))]=row(1.59,speed)
        self.assertEqual(pick(),dict(post,draft_vocab=131072,vocab_sha='sha'))
        seen[search.key(post)]['agent']['ok']=False
        self.assertIsNone(pick())
    def test_broad_gain(self):
        def row(speed,decode):
            cases={k:dict(tps=decode) for k in ('agent','prose','code','copy','edit')}
            return dict(context=131072,ffn_layers=40,score=dict(parity=True),
                        repeat=dict(parity=True,cases=cases,geomean=decode,floor=speed),
                        agent=dict(ok=True,floor=speed))
        ref=row(1.56,1.9)
        self.assertFalse(search.broad_gain(row(1.56,2.1),ref))
        self.assertFalse(search.broad_gain(row(1.57,1.95),ref))
        r=row(1.57,2.05)
        self.assertTrue(search.broad_gain(r,ref))
        r['repeat']['cases']['code']['tps']=1.85
        self.assertFalse(search.broad_gain(r,ref))
        del r['repeat']['cases']['code']
        self.assertFalse(search.broad_gain(r,ref))
        self.assertFalse(search.broad_gain({},ref))
