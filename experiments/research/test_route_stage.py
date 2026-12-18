import random
import unittest
from search import check_remote

class RouteStage(unittest.TestCase):
    def test_coverage(self):
        lines=[f'q4_route_stage verified layer={i} n=4' for i in range(40)]
        cfg=dict(route_stage=True)
        result={}
        check_remote(cfg,result,'\n'.join(lines))
        self.assertEqual(result['route_stage_checks'],40)
        for bad in [lines[:-1],lines+[lines[0]],lines[:-1]+[lines[0]],
                    lines[:-1]+[lines[-1].replace('n=4','n=13')]]:
            with self.assertRaises(RuntimeError):
                check_remote(cfg,{},'\n'.join(bad))

    def test_schedule(self):
        rng=random.Random(731)
        for n in range(2,13):
            for count in [8,16,64,256]:
                for off in [set(),set(range(256)),set(rng.sample(range(256),128))]:
                    raw=sum([rng.sample(range(count),8) for i in range(n)],[])
                    ids=[v if v not in off else -1 for v in raw]
                    active=[i for i,e in enumerate(ids) if e>=0]
                    oracle=sorted(active,key=ids.__getitem__)
                    dest={}
                    rows={}
                    for j,e in enumerate(ids):
                        if e<0:continue
                        first=ids.index(e)
                        start=sum(0<=v<e for v in ids)
                        prior=ids[:j].count(e)
                        self.assertNotIn((first,j//8),dest)
                        dest[first,j//8]=j%8
                        rows[start+prior]=j
                    self.assertEqual([rows[i] for i in range(len(active))],oracle)
                    self.assertEqual(sorted(8*token+slot for (_,token),slot in dest.items()),active)

    def test_clear(self):
        for n in [2,4,8,12]:
            local=[i if i%3==0 else -1 for i in range(n*8)]
            peer=[i if i%3==1 else -1 for i in range(n*8)]
            cleared=[slot*2048+lane+v*256 for slot in range(n*8)
                     if local[slot]<0 and peer[slot]<0 for lane in range(256) for v in range(8)]
            self.assertEqual(sorted(cleared),[i for i in range(n*8*2048) if (i//2048)%3==2])
        cfg=dict(route_clear=True)
        trace=''.join(f'q4_route_clear verified layer={i} n=4\n' for i in range(40))
        check_remote(cfg,{},trace)
        with self.assertRaises(RuntimeError):
            check_remote(cfg,{},trace.replace('clear','stage'))
