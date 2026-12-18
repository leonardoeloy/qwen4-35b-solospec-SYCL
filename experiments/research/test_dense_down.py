"""Layout checks for the compact down projection. Actual math is checked on both GPUs."""
import unittest
from random import Random
import search

class CompactRows(unittest.TestCase):
    def test_cross_tile_loads(self):
        rng=Random(81)
        for n in range(2,17):
            nt=8*n
            for shape in ('disjoint','shared','mixed'):
                routes=[rng.sample(range(8),8) if shape=='shared' else
                        list(range(i*8,i*8+8)) if shape=='disjoint' else
                        rng.sample(range(32),8) for i in range(n)]
                for cutoff in (0,8,16,256):
                    tiles={}
                    for i,row in enumerate(routes):
                        for j,expert in enumerate(row):
                            if expert<cutoff:tiles.setdefault(expert,[]).append(8*i+j)
                    cols=nt+16
                    values=[None]*(cols*2*3)
                    start=0
                    for tile in tiles.values():
                        self.assertLessEqual(len(tile),16)
                        for ix,slot in enumerate(tile):
                            for k in range(0,6,2):
                                dst=k*cols+2*(start+ix)
                                values[dst:dst+2]=[slot*6+k,slot*6+k+1]
                        start+=len(tile)
                    start=0
                    for tile in tiles.values():
                        for k in range(0,6,2):
                            row=values[k*cols:(k+2)*cols]
                            loaded=row[2*start:2*start+32]
                            self.assertEqual(len(loaded),32)
                            self.assertEqual(loaded[:len(tile)*2],
                                [slot*6+k+j for slot in tile for j in range(2)])
                        start+=len(tile)

    def test_single_request_submission(self):
        c=dict(token_pack=True,dense_down=True,depth=11,streak=6,burst=.99999,survival=.98,threads=6)
        seen={search.key(c):dict(score=dict(parity=True),repeat=dict(parity=True,floor=1.5),
              agent=dict(ok=True,floor=1.55),context=131072,ffn_layers=40)}
        for mode in ('deferred','compute_copy'):
            config=search.tune_verified(c,seen)
            self.assertEqual(config,dict(c,submission=mode))
            self.assertTrue(all(k.startswith('UR_L0_') for k in search.submission_env(mode)))
            seen[search.key(config)]=dict(error='failed')
        self.assertEqual(search.tune_verified(c,seen),dict(c,depth=7))
        with self.assertRaises(ValueError):search.submission_env('invalid')

    def test_coverage(self):
        cfg=dict(paired=True,dense_down=True)
        trace=''.join(f'q4_{kind} verified bank={i} nt=32\n' for kind in ('pair','dense')
                      for i in range(1,41))*2
        r={}
        search.check_remote(cfg,r,trace)
        self.assertEqual(r,dict(paired_checks=80,down_checks=80))
        with self.assertRaises(RuntimeError):
            search.check_remote(cfg,{},trace.replace('dense verified bank=21','dense verified bank=2',1))

class WideCoverage(unittest.TestCase):
    def test_full_width(self):
        cfg=dict(wide16=True)
        trace=''.join(f'q4_{name}16 verified bank={bank} nt=128\n' for name in ('pair','dense')
                      for bank in range(1,41) for gpu in range(2))
        out={}
        search.check_remote(cfg,out,trace)
        self.assertEqual(out,{'pair16_checks':80,'dense16_checks':80})
        for bad in ('',trace.replace('nt=128','nt=96',1),trace.replace('bank=40','bank=39')):
            with self.assertRaises(RuntimeError):search.check_remote(cfg,{},bad)
