from unittest import TestCase
from search import check_remote,backend_path

class HistoryAppend(TestCase):
    def test_layout(self):
        d=8192
        for n in range(2,13):
            for t in range(n+3):
                for c in (0,1,4095,4096,8191):
                    k=t*d+c
                    addr=k if k//d<3 else (k//d-3)*12288+k%d
                    self.assertEqual(addr,t*d+c if t<3 else (t-3)*12288+c)
                    self.assertLess(addr,3*d if t<3 else n*12288)

    def test_checks(self):
        cfg=dict(replay_window=True)
        self.assertEqual(backend_path(dict(cfg,rolling_conv=True)).parent.name,'window')
        trace=''.join(f'q4_window verified layer={i} n=4\n' for i in range(40) if i%4!=3)
        out={}
        check_remote(cfg,out,trace)
        self.assertEqual(out,dict(window_checks=60))
        for bad in (trace+trace,trace.split('\n',1)[1],trace.replace('n=4','n=13'),trace.replace('layer=2 ','layer=3 ')):
            with self.assertRaises(RuntimeError):check_remote(cfg,{},bad)

    def test_gate(self):
        cfg=dict(replay_gate=True)
        self.assertEqual(backend_path(dict(cfg,rolling_conv=True)).parent.name,'gate')
        self.assertEqual(backend_path(dict(cfg,replay_window=True)).parent.name,'windowgate')
        trace=''.join(f'q4_gate verified layer={i} n=4\n' for i in range(40) if i%4!=3)
        out={}
        check_remote(cfg,out,trace)
        self.assertEqual(out,dict(gate_checks=30))
        for bad in (trace+trace,trace.split('\n',1)[1],trace.replace('n=4','n=1'),trace.replace('layer=2 ','layer=3 ')):
            with self.assertRaises(RuntimeError):check_remote(cfg,{},bad)
        for t in range(12):
            for h in range(32):
                for v in range(32):
                    self.assertEqual((t*3072+h*32+v)*4,t*12288+h*128+v*4)
