import unittest
import search

class Weighted(unittest.TestCase):
    def test_geometry(self):
        for n in range(2,13):
            for j in range(n*2048):
                off=(j//2048)*8*2048+j%2048
                self.assertEqual(off+7*2048,(j//2048*8+7)*2048+j%2048)
                self.assertLess(off+7*2048,n*8*2048)
    def test_guard(self):
        a=dict(weighted=True)
        rows=[f'q4_weighted verified ffn_moe_out-{i} n=4' for i in range(40)]
        out={}
        search.check_remote(a,out,'\n'.join(rows))
        self.assertEqual(out['weighted_checks'],40)
        self.assertEqual(search.backend_path(a).parent.name,'weighted')
        for broken in [rows[:-1],rows[:-1]+rows[:1],rows[:39]+[rows[39].replace('n=4','n=1')]]:
            with self.assertRaises(RuntimeError):search.check_remote(a,{},'\n'.join(broken))
    def test_both(self):
        a=dict(hcpost=True,weighted=True)
        self.assertEqual(search.backend_path(a).parent.name,'weightedpost')
        weighted=[f'q4_weighted verified ffn_moe_out-{i} n=4 alias={int(i==39)}' for i in range(40)]
        post=[f'q4_hcpost verified {k}-{i} n=4' for i in range(40) for k in ('hc_combine','l_last')]
        for incomplete in (weighted,post):
            with self.assertRaises(RuntimeError):search.check_remote(a,{},'\n'.join(incomplete))
        out={}
        search.check_remote(a,out,'\n'.join(weighted+post))
        self.assertEqual(out,dict(post_checks=80,weighted_checks=40))
