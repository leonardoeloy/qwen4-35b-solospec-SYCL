import unittest
from search import long_checks


class FusionCoverage(unittest.TestCase):
    def test_exact_coverage(self):
        lines = [f'q4_long_{op} verified {name}-{i} n={n}'
                 for op,names in [('weighted',['ffn_moe_out']),('hcpost',['hc_combine','l_last'])]
                 for name in names for i in range(40) for n in (14,338)]
        self.assertEqual(sum(long_checks(3,'\n'.join(lines)).values()),240)
        self.assertEqual(sum(long_checks(1,'\n'.join(lines)).values()),80)
        for bad in [lines[:-1],lines+[lines[0]],lines[1:]+[lines[2]],
                    [s.replace('n=338','n=14') for s in lines]]:
            with self.assertRaises(RuntimeError):
                long_checks(3,'\n'.join(bad))
