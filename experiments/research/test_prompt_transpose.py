import unittest
import search

class Transpose(unittest.TestCase):
    def test_boundaries_and_order(self):
        # Compare packed offsets for a full work group, a partial group,
        # and empty guard groups at both ends of the K dimension.
        for n in (13,14,17,255,256,257,511,512):
            pitch=(8*n+15)//16*16+32
            for active in (8*n,8*n-1,0):
                for dim in (512,2048):
                    for base in (0,dim-32):
                        for first in sorted({0,8*n//16*16,8*n//16*16-16,pitch-16}):
                            tile={}
                            for i in range(16):
                                if first+i>=active:continue
                                for j in range(16):
                                    for u in range(2):
                                        tile[2*(17*i+j)+u]=(first+i,base+2*j+u)
                            seen=set()
                            for j in range(16):
                                if first+j>=active:continue
                                for i in range(16):
                                    for u in range(2):
                                        row,k=tile[2*(17*j+i)+u]
                                        dst=(base+2*i)*pitch+2*(first+j)+u
                                        self.assertEqual(dst,(k//2)*2*pitch+2*row+k%2)
                                        self.assertLess(dst,pitch*dim)
                                        seen.add(dst)
                            self.assertEqual(len(seen),len(tile))
    def test_coverage(self):
        cfg=dict(prompt_pack=True,dense_prompt=True,transpose_prompt=True)
        self.assertEqual(search.backend_path(cfg).parent.name,'transpose')
        trace=''.join(f'q4_transpose_prompt layer={i} n={n}\n'
                      for n in (14,330) for i in range(40))
        search.check_remote(cfg,{},trace)
        with self.assertRaises(RuntimeError):
            search.check_remote(cfg,{},trace.replace('transpose','dense'))
