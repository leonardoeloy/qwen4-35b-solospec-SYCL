"""CPU layout oracle for token_pack.inc. Device checks run in pair_check.inc."""
import unittest,random

class TokenPack(unittest.TestCase):
    def test_routing(self):
        rng=random.Random(30619)
        for n in range(2,17):
            for shape in ('shared','disjoint','random','skips'):
                # Permuted slots and repeated experts across tokens.
                routes=[rng.sample(range(8),8) if shape=='shared' else
                        rng.sample(range(i*8,i*8+8),8) if shape=='disjoint' else
                        rng.sample(range(32),8) for i in range(n)]
                if shape=='skips':
                    for row in routes:row[2::3]=[-1,-1]
                with self.subTest(n=n,shape=shape):
                    self.check_layout(routes)

    def check_layout(self,routes):
        n=len(routes)
        d=64
        x=list(range(n*d))
        # VNNI pairs for 16 token lanes and all feature rows.
        packed=[x[lane*d+2*row+j] if lane<n else 0 for row in range(d//2)
                for lane in range(16) for j in (0,1)]
        expected={(i,slot):e for i,row in enumerate(routes)
                  for slot,e in enumerate(row) if e>=0}
        seen={}
        for e in set(expected.values()):
            tile=[(i,slot) for (i,slot),v in expected.items() if v==e]
            slots=[-1]*16
            for i,slot in tile:
                self.assertEqual(slots[i],-1)
                slots[i]=slot
            for lane,slot in enumerate(slots):
                if slot<0:continue
                self.assertNotIn((lane,slot),seen)
                seen[lane,slot]=e
                self.assertEqual([packed[32*(k//2)+2*lane+k%2] for k in range(d)],
                                 x[lane*d:(lane+1)*d])
        self.assertEqual(seen,expected)

if __name__=='__main__':unittest.main()
