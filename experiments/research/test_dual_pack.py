from pathlib import Path
import random, unittest
import search,dual_pack

class DualPack(unittest.TestCase):
    def test_live_coverage(self):
        cfg=dict(input_mode='dualpack')
        self.assertEqual(search.backend_path(dict(cfg,dense_prompt=True)).parent.name,'dualpack')
        trace=''.join(f'q4_dual_pack layer={i} push=1\n' for i in range(40))
        result={}
        search.check_remote(cfg,result,trace)
        self.assertEqual(result['input_checks'],40)
        for bad in (trace.split('\n',1)[1],trace.replace('dual_pack','fused_input'),trace+trace):
            with self.assertRaises(RuntimeError):search.check_remote(cfg,{},bad)
    def test_source(self):
        src=Path(__file__).resolve().parent/'build/pull/pull.hpp'
        if not src.exists():self.skipTest('build pull first')
        s=dual_pack.patch(src.read_text())
        self.assertIn('r>=256?-1:',s)
        self.assertEqual(s.count('nullptr,true);'),2)
        body=s[s.index('const bool other='):s.index('    peer->q.ext_oneapi_submit_barrier({ready});')]
        self.assertNotIn('return;',body)
        self.assertEqual(body.count('it.barrier('),4)

    def test_repeated_routes(self):
        rng=random.Random(112)
        for n in range(2,13):
            for bank in (8,24,256):
                rank=rng.sample(range(256),256)
                route=[v for _ in range(n) for v in rng.sample(range(bank),8)]
                ranks=sorted({rank[e] for e in route})
                remote=set(ranks[:(len(ranks)+1)//2]) & set(range(80))
                covered=set()
                for peer in (False,True):
                    ids=[(rank[e] if peer else e) if (rank[e] in remote)==peer else -1 for e in route]
                    slots=set()
                    dense={}
                    for j,e in enumerate(ids):
                        if e<0:continue
                        self.assertNotIn(j,covered)
                        covered.add(j)
                        loc=(ids.index(e),j//8)
                        self.assertNotIn(loc,slots)
                        slots.add(loc)
                        pos=sum(0<=v<e for v in ids)+ids[:j].count(e)
                        dense[pos]=j
                    self.assertEqual([dense[i] for i in range(len(dense))],sorted(
                        [i for i,v in enumerate(ids) if v>=0],key=ids.__getitem__))
                self.assertEqual(covered,set(range(n*8)))

    def test_local(self):
        cfg=dict(input_mode='localpack')
        src=Path(__file__).resolve().parent/'build/pull/pull.hpp'
        if not src.exists():self.skipTest('build pull first')
        s=dual_pack.local_pack(src.read_text())
        self.assertIn('if(col<n)b[col*D+k+u]=v;',s)
        self.assertNotIn('rp[2*pos+u]=v;',s)
        self.assertIn('peer->run(nt,copy.weights,dst,remote,count,b);',s)
        trace=''.join(f'q4_local_pack layer={i} pull=1\n' for i in range(40))
        search.check_remote(cfg,{},trace)
        with self.assertRaises(RuntimeError):search.check_remote(dict(input_mode='dualpack'),{},trace)
