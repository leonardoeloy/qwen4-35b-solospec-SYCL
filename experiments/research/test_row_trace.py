import unittest
try:
    import numpy as np
except ImportError:np=None

@unittest.skipIf(np is None,'run in research venv')
class TestTrace(unittest.TestCase):
    def test_first(self):
        from compare_rows import compare
        for axis in range(4):
            a=np.zeros([4 if i==axis else 8 for i in range(4)],dtype='f4')
            b=np.ones((8,8,8,8),dtype='f4')
            b.swapaxes(0,axis)[0]=0
            self.assertEqual(compare(a,b)['changed'],0)
            b[0,0,0,0]=7
            x=compare(a,b)
            self.assertEqual((x['changed'],x['max_abs'],x['axis']),(1,7,axis))
    def test_incompatible(self):
        from compare_rows import compare
        x=np.zeros((4,4,8,8))
        for y in (x,np.zeros((8,8,8,8)),np.zeros((4,7,8,8))):
            self.assertIsNone(compare(x,y))
    def test_masked_infinities(self):
        from compare_rows import compare
        x=np.full((8,4,1,1),-np.inf)
        y=np.full((8,8,1,1),-np.inf)
        self.assertEqual(compare(x,y)['changed'],0)
        y[0,0,0,0]=0
        self.assertIsNone(compare(x,y))

class SnapshotCoverage(unittest.TestCase):
    def test_coverage(self):
        from search import route_consistency_checks
        markers=[f'q4_route_snapshot width=8 layer={i}' for i in [0,1,2,*range(23,38)]]
        self.assertEqual(route_consistency_checks('\n'.join(markers)),18)
        for bad in (markers[1:],markers+markers[:1],markers+['q4_route_snapshot width=4 layer=0']):
            with self.assertRaises(RuntimeError):route_consistency_checks('\n'.join(bad))
    def test_wider(self):
        from search import route_consistency_checks
        markers=[f'q4_route_snapshot width={w} layer={i}' for w in (8,12) for i in [0,1,2,*range(23,38)]]
        self.assertEqual(route_consistency_checks('\n'.join(markers),True),36)
        with self.assertRaises(RuntimeError):route_consistency_checks('\n'.join(markers[:18]),True)
