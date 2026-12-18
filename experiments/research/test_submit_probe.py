import unittest
from submit_probe import analyze,summarize
from search import validate_options

class SubmissionTest(unittest.TestCase):
    def test_validation(self):
        validate_options(['--submit-probe'])
        with self.assertRaises(ValueError):validate_options(['--submit-prob'])

    def test_dispatch(self):
        rows=[]
        for i in range(10):
            a=i*20000000
            rows.extend([[0,4,a,a+15000000,0,6000000,40,1000000],
                         [1,1,a+16000000,a+17000000,0,500000,0,0]])
        sample=analyze(rows,25)
        self.assertEqual(sample,dict(rounds=10,target_ms=16,thread_ms=6,spin_ms=1))
        rows[1][7]=1000
        with self.assertRaises(ValueError):analyze(rows,25)
        rows[1][7]=0
        rows[2][6]=39
        with self.assertRaises(ValueError):analyze(rows,25)
        rows[2][6]=40
        with self.assertRaises(ValueError):analyze(rows,50)

    def test_exposure(self):
        samples=[dict(us=u,target_ms=16+u*.02,thread_ms=6+u*.04,spin_ms=u*.04,
                      wall_ms=900,exact=True) for u in (0,25,50,100)*2]
        self.assertEqual(summarize(samples)['stats'][50]['exposed_fraction'],.5)
        with self.assertRaises(ValueError):summarize(samples[:-1])
