import random
import unittest
from peer_rows import assignments, checks

class PeerRowsTests(unittest.TestCase):
    def test_edges(self):
        self.assertEqual(assignments([0,0,0,79,80,255]),([0,79],[79,0]))
        self.assertEqual(assignments([0,0,79,80,1]),([0,1],[1,79]))
        self.assertEqual(assignments([80,255]),([],[]))
        with self.assertRaises(ValueError):assignments([256])

    def test_bitmap(self):
        rng=random.Random(712)
        for n in [3,4,8,12]:
            for _ in range(200):
                routes=[rng.randrange(rng.choice([8,80,256])) for _ in range(8*n)]
                old,new=assignments(routes)
                bits=multi=0
                for e in routes:
                    if e<80:multi|=bits&(1<<e)
                    bits|=1<<e
                single=(bits&((1<<80)-1))&~multi
                def remote(e):
                    before=0
                    if (multi>>e)&1:
                        before+=single.bit_count()
                        word=multi
                    else:word=single
                    before+=(word&((1<<e)-1)).bit_count()
                    return e<80 and before<(bits.bit_count()*50+50)//100
                self.assertEqual({e for e in routes if remote(e)},set(new))
                self.assertEqual(len(old),len(new))

    def test_markers(self):
        trace=''.join(f'q4_peer_rows layer={i} nt=32\n' for i in range(40))
        self.assertEqual(checks(trace),40)
        with self.assertRaises(ValueError):checks(trace+trace)
        with self.assertRaises(ValueError):checks(trace.replace('layer=0 ','layer=1 '))
