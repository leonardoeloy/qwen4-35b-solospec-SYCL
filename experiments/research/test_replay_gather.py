import unittest
import search

class ReplayGather(unittest.TestCase):
    def test_boundaries(self):
        sizes=[24576,49152,768]
        for j in range(sum(sizes)):
            k=0 if j<24576 else (1 if j<73728 else 2)
            col=j-[0,24576,73728][k]
            self.assertTrue(0<=col<sizes[k])
            self.assertEqual(sum(sizes[:k])+col,j)
    def test_checks(self):
        a=dict(replay_gather=True,dense_prompt=True)
        self.assertEqual(search.backend_path(a).parent.name,'replaygather')
        trace=''.join(f'q4_replay_gather verified layer={i}\n' for i in range(40) if i%4!=3)
        result={}
        search.check_remote(a,result,trace)
        self.assertEqual(result['replay_checks'],90)
        for t in (trace.split('\n',1)[1],trace+trace,trace.replace('layer=2\n','layer=3\n')):
            with self.assertRaises(RuntimeError):search.check_remote(a,{},t)

    def test_complementary_gate(self):
        from unittest.mock import patch
        base={'a':0}
        slow=dict(ladder='test',second=.6)
        fast=dict(ladder='test',second=.97)
        def data(speed):
            return dict(score=dict(parity=True),repeat=dict(parity=True,floor=1.71),
                        agent=dict(ok=True,floor=speed),context=131072,ffn_layers=40)
        seen={search.key(base):data(1.72)}
        for cfg,speed in [(slow,1.79),(fast,1.81)]:
            seen[search.key(cfg)]=data(speed)
            seen[search.key(dict(cfg,restart_of=search.key(cfg)))]=data(speed)
            seen[search.key(dict(cfg,stability=True,audit_reps=search.FINAL_REPS))]=dict(quality=dict(candidate=True))
        with patch.object(search,'confirmed_floor',return_value=1.71),patch.object(search,'reliable',side_effect=bool):
            def pick():return search.complementary_draft(seen,[slow,fast],base)
            self.assertEqual(pick(),fast)
            seen[search.key(fast)]['score']['parity']=False
            self.assertEqual(pick(),slow)
            seen[search.key(dict(slow,restart_of=search.key(slow)))]['repeat']['floor']=1.6
            self.assertIsNone(pick())
