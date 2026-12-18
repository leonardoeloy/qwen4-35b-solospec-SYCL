"""Check the fused schedule against independent grouping by expert."""
from random import Random
import unittest
import search

class RoutePack(unittest.TestCase):
    def test_schedule(self):
        rng=Random(33071)
        for width in range(2,13):
            for experts in (8,16,80,256):
                for cutoff in (0,1,8,40,80,256):
                    rows=[rng.sample(range(experts),8) for _ in range(width)]
                    ids=[e if e<cutoff else -1 for row in rows for e in row]
                    reference=sorted((e,i) for i,e in enumerate(ids) if e>=0)
                    out=[None]*len(reference)
                    slots={}
                    tiles={}
                    for i,e in enumerate(ids):
                        if e<0:continue
                        start=sum(0<=v<e for v in ids)
                        size=ids.count(e)
                        first=ids.index(e)
                        pos=start+ids[:i].count(e)
                        self.assertIsNone(out[pos])
                        out[pos]=(e,i)
                        self.assertNotIn((first,i//8),slots)
                        slots[first,i//8]=i%8
                        if i==first:tiles[first]=(e,start,start+size)
                    self.assertEqual(out,reference)
                    for first,(e,begin,end) in tiles.items():
                        self.assertEqual([(e,8*t+slots[first,t]) for t in range(width)
                            if (first,t) in slots],reference[begin:end])
    def test_reference_required(self):
        trace=''.join(f'q4_routes verified bank={i} nt=32\n' for i in range(1,41))*2
        result={}
        search.check_remote(dict(route_pack=True),result,trace)
        self.assertEqual(result['route_checks'],80)
        with self.assertRaises(RuntimeError):
            search.check_remote(dict(route_pack=True),{},trace.replace('bank=20','bank=21',1))
