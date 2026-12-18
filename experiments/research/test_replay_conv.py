import unittest
import search

class ReplayConv(unittest.TestCase):
    def test_index(self):
        d=8192
        for n in range(2,13):
            for t in range(n):
                for c in (0,1,127,128,2048,d-1):
                    j=t*d+c
                    for k in range(4):
                        old=c*(n+3)+t+k
                        self.assertEqual(j+k*d,(old%(n+3))*d+old//(n+3))
                        self.assertLess(j+k*d,(n+3)*d)
    def test_checks(self):
        cfg=dict(replay_conv=True)
        tr=''.join(f'q4_replay_conv verified layer={i} temp={i%2} n=4\n' for i in range(40) if i%4!=3)
        out={}
        search.check_remote(cfg,out,tr)
        self.assertEqual(out,dict(conv_checks=30,conv_temp=10))
        for bad in (tr+tr,tr.split('\n',1)[1],tr.replace('n=4','n=13'),tr.replace('layer=2 ','layer=3 ')):
            with self.assertRaises(RuntimeError):search.check_remote(cfg,{},bad)

    def test_rolling_alias(self):
        for n in range(2,13):
            d=17
            x=[(i*71)%113 for i in range(d*(n+3))]
            buf=x.copy()
            for c in range(d):
                a,b,h=buf[c:c+3*d:d]
                for t in range(n):
                    j=t*d+c
                    v=buf[j+3*d]
                    buf[j]=a-2*b+3*h-4*v
                    a,b,h=b,h,v
            self.assertEqual(buf[:n*d],[sum(w*x[j+k*d] for k,w in enumerate((1,-2,3,-4))) for j in range(n*d)])
        self.assertEqual(search.backend_path(dict(replay_conv=True,rolling_conv=True)).parent.name,'rollingconv')
